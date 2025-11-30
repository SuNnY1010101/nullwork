import logging
import random

import torch
from torch.cuda.amp import autocast as autocast
import torch.nn as nn

from minigpt4.common.registry import registry
from minigpt4.models.base_model import BaseModel
from transformers import StoppingCriteria, StoppingCriteriaList

from minigpt4.conversation.conversation import StoppingCriteriaSub


class MiniGPTBase(BaseModel):
    """
    MiniGPT-4和MiniGPT-v2的基类，定义了多模态模型的核心架构和处理流程。
    负责：1)初始化视觉编码器和LLM 2)多模态融合 3)生成和训练
    """

    def __init__(
            self,
            vit_model="eva_clip_g",  # 视觉编码器类型（默认EVA-CLIP）
            img_size=224,  # 输入图像尺寸
            drop_path_rate=0,  # ViT的随机深度drop率
            use_grad_checkpoint=False,  # 是否使用梯度检查点（节省显存）
            vit_precision="fp16",  # ViT计算精度（fp16/bf16/fp32）
            freeze_vit=True,  # 是否冻结视觉编码器参数
            llama_model="",  # LLaMA模型路径或名称
            max_txt_len=32,  # 最大文本长度
            max_context_len=3800,  # 最大上下文长度（防止OOM）
            prompt_template="",  # 提示词模板
            end_sym='\n',  # 答案结束符号
            low_resource=False,  # 低资源模式（8bit量化+CPU卸载）
            device_8bit=0,  # 8bit模型所在设备
            lora_r=0,  # LoRA秩（0=不使用LoRA）
            lora_target_modules=["q_proj", "v_proj"],  # LoRA作用层
            lora_alpha=16,  # LoRA缩放系数
            lora_dropout=0.05,  # LoRA dropout
    ):
        super().__init__()

        # 初始化LLaMA模型和分词器（核心语言模型）
        self.llama_model, self.llama_tokenizer = self.init_llm(
            llama_model_path=llama_model,
            low_resource=low_resource,
            low_res_device=device_8bit,
            lora_r=lora_r,
            lora_target_modules=lora_target_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )

        # 初始化视觉编码器（CLIP ViT）和LayerNorm
        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            vit_model, img_size, drop_path_rate, use_grad_checkpoint, vit_precision, freeze_vit
        )

        self.max_txt_len = max_txt_len
        self.max_context_len = max_context_len
        self.end_sym = end_sym

        self.prompt_template = prompt_template
        self.prompt_list = []  # 存储多个提示模板供训练时随机选择

    def vit_to_cpu(self):
        """将视觉编码器移至CPU（低资源模式）"""
        self.ln_vision.to("cpu")
        self.ln_vision.float()
        self.visual_encoder.to("cpu")
        self.visual_encoder.float()

    def get_context_emb(self, prompt, img_list):
        """
        将文本提示和图片embedding交错融合，构建多模态输入序列。
        核心函数，定义了文本-图像的排列方式。

        参数:
            prompt: 包含<ImageHere>占位符的文本提示（如"描述<ImageHere>中的物体"）
            img_list: 图片embedding列表（每个元素形状[1, num_patches, hidden_dim]）

        返回:
            mixed_embs: 融合后的完整embedding，形状[1, total_seq_len, hidden_dim]
        """
        device = img_list[0].device  # 确保所有tensor在同一设备

        # 按<ImageHere>分割文本（得到N+1段）
        prompt_segs = prompt.split('<ImageHere>')

        # 断言：分割段数必须等于图片数+1（保证每个占位符都有对应图片）
        assert len(prompt_segs) == len(img_list) + 1, "Unmatched numbers of image placeholders and images."

        # 将每段文本tokenize并转为embedding
        # add_special_tokens=i==0: 只在第一段加BOS标记，避免重复
        seg_tokens = [
            self.llama_tokenizer(
                seg, return_tensors="pt", add_special_tokens=i == 0).to(device).input_ids
            for i, seg in enumerate(prompt_segs)
        ]

        # 将token IDs转换为embedding向量
        seg_embs = [self.embed_tokens(seg_t) for seg_t in seg_tokens]

        # 交错融合：文本0 + 图片0 + 文本1 + 图片1 + ... + 文本N
        # zip(seg_embs[:-1], img_list) 将前N段文本与N张图片配对
        # for emb in pair 将每对展开为[text_emb, img_emb]序列
        # + [seg_embs[-1]] 追加最后一段文本（无对应图片）
        mixed_embs = [emb for pair in zip(seg_embs[:-1], img_list) for emb in pair] + [seg_embs[-1]]

        # 在序列维度拼接所有embedding片段
        mixed_embs = torch.cat(mixed_embs, dim=1)
        return mixed_embs

    def prompt_wrap(self, img_embeds, atts_img, prompts, lengths=None):
        """
        包装提示词和图像embedding，支持批量处理、填充和截断。
        比get_context_emb更复杂，处理变长序列和右对齐填充。

        参数:
            img_embeds: 图片embedding [batch, num_patches, hidden_dim]
            atts_img: 图片attention mask [batch, num_patches]
            prompts: 文本提示列表（批量）
            lengths: 每张图片的有效patch数（用于视频等变长输入）

        返回:
            wrapped_embs: 填充后的embedding [batch, max_len, hidden_dim]
            wrapped_atts: 填充后的attention mask [batch, max_len]
        """
        # 无提示词：直接返回图片embedding（纯视觉任务）
        if prompts is None or len(prompts) == 0:
            return img_embeds, atts_img

        # 无图片：只返回文本embedding（纯文本任务）
        elif img_embeds is None:
            self.llama_tokenizer.padding_side = "right"
            prompt_tokens = self.llama_tokenizer(
                prompts,
                return_tensors="pt",
                padding="longest",  # 批量填充到最长
                add_special_tokens=False
            ).to(self.device)
            prompt_embeds = self.embed_tokens(prompt_tokens.input_ids)
            atts_prompt = prompt_tokens.attention_mask
            return prompt_embeds, atts_prompt

        # 多模态任务：将提示词和图片交错拼接
        else:
            emb_lists = []
            if isinstance(prompts, str):  # 如果是单个字符串，复制到batch大小
                prompts = [prompts] * len(img_embeds)

            # 遍历batch中每个样本
            for idx, (each_img_embed, each_prompt) in enumerate(zip(img_embeds, prompts)):
                pn = each_img_embed.shape[-2]  # 每张图的patch数（如256）

                # 处理变长输入（如视频）：按lengths截断到有效patch
                if lengths is not None:
                    each_img_embed = each_img_embed.reshape(-1, each_img_embed.shape[-1])
                    each_img_embed = each_img_embed[:lengths[idx] * pn]

                # 分割提示词
                p_segs = each_prompt.split('<ImageHere>')
                interleave_emb = []

                # 交错拼接每段文本和对应图片块
                for idx, seg in enumerate(p_segs[:-1]):
                    p_tokens = self.llama_tokenizer(
                        seg, return_tensors="pt", add_special_tokens=False).to(img_embeds.device)
                    p_embed = self.embed_tokens(p_tokens.input_ids)
                    # 取对应位置的图片块（支持多图）
                    interleave_emb.append(torch.cat([p_embed, each_img_embed[None][:, idx * pn:(idx + 1) * pn]], dim=1))

                # 拼接所有交错片段和最后一段文本
                wrapped_emb = torch.cat(interleave_emb, dim=1)
                p_tokens = self.llama_tokenizer(
                    p_segs[-1], return_tensors="pt", add_special_tokens=False).to(img_embeds.device)
                p_embed = self.embed_tokens(p_tokens.input_ids)
                wrapped_emb = torch.cat([wrapped_emb, p_embed], dim=1)
                emb_lists.append(wrapped_emb)

            # 获取每个embedding的长度
            emb_lens = [emb.shape[1] for emb in emb_lists]

            # 创建填充用的embedding（pad token）
            pad_emb = self.embed_tokens(torch.tensor(self.llama_tokenizer.pad_token_id, device=img_embeds.device))

            # 计算最大长度（不超过上下文限制）
            max_length = max(emb_lens) if max(emb_lens) < self.max_context_len else self.max_context_len

            # 创建填充后的embedding和attention mask
            wrapped_embs = pad_emb.expand(len(emb_lens), max_length, -1).clone()
            wrapped_atts = torch.zeros([len(emb_lens), max_length], dtype=torch.int, device=img_embeds.device)

            # 将每个embedding复制到填充后的tensor中
            for i, emb in enumerate(emb_lists):
                length = emb_lens[i] if emb_lens[i] < self.max_context_len else self.max_context_len
                wrapped_embs[i, :length] = emb[:, :length]
                wrapped_atts[i, :length] = 1  # 有效位置标记为1

            return wrapped_embs, wrapped_atts

    def concat_emb_input_output(self, input_embs, input_atts, output_embs, output_atts):
        """
        将输入embedding和输出embedding在序列维度上拼接。
        用于训练时构建完整的输入-输出序列。

        参数:
            input_embs: 输入embedding [batch, input_len, hidden_dim]
            input_atts: 输入attention mask [batch, input_len]
            output_embs: 输出embedding [batch, output_len, hidden_dim]
            output_atts: 输出attention mask [batch, output_len]

        返回:
            cat_embs: 拼接后的embedding [batch, total_len, hidden_dim]
            cat_atts: 拼接后的attention mask [batch, total_len]
            input_lens: 每个样本的输入长度列表
        """
        input_lens = []
        cat_embs = []
        cat_atts = []

        # 遍历batch中每个样本
        for i in range(input_embs.size(0)):
            input_len = input_atts[i].sum()  # 计算输入实际长度（不含填充）
            input_lens.append(input_len)

            # 拼接顺序：输入（有效部分）+ 输出 + 输入（填充部分，保持形状）
            cat_embs.append(
                torch.cat([
                    input_embs[i][:input_len],  # 有效输入
                    output_embs[i],  # 输出
                    input_embs[i][input_len:]  # 输入的填充部分
                ])
            )
            cat_atts.append(
                torch.cat([
                    input_atts[i][:input_len],  # 输入mask
                    output_atts[i],  # 输出mask
                    input_atts[i][input_len:]  # 填充mask（0）
                ])
            )

        # 堆叠为batch tensor
        cat_embs = torch.stack(cat_embs)
        cat_atts = torch.stack(cat_atts)
        return cat_embs, cat_atts, input_lens

    def tokenize_conversation(self, conv_q, conv_a):
        """
        将多轮对话tokenize并构建训练目标。
        关键特性：只对答案部分计算损失（输入部分mask为-100）。

        参数:
            conv_q: 问题列表 [batch, num_turns]
            conv_a: 答案列表 [batch, num_turns]

        返回:
            to_regress_token_ids: 完整token序列 [batch, max_len]
            to_regress_token_attn: attention mask [batch, max_len]
            targets: 训练目标（答案位置为真实token，输入位置为-100） [batch, max_len]
        """
        to_regress_token_ids_list = []
        targets_list = []

        batch_size = len(conv_q)
        for batch_idx in range(batch_size):
            questions, answers = conv_q[batch_idx], conv_a[batch_idx]
            connect_sym = samples['connect_sym'][0]  # 多轮对话连接符

            # 分割多轮对话
            questions = [q.split(connect_sym) for q in questions]
            conv_a = [a.split(connect_sym) for a in conv_a]

            # 应用提示模板
            conv_q = [[self.prompt_template.format(item) for item in items] for items in conv_q]

            # Tokenize（跳过第一轮问题，已在prompt_wrap中处理）
            questions = [self.llama_tokenizer(self.llama_tokenizer.bos_token + q,
                                              return_tensors="pt",
                                              add_special_tokens=False).to(self.device) for q in questions[1:]]
            answers = [self.llama_tokenizer(a + self.end_sym,
                                            return_tensors="pt",
                                            add_special_tokens=False).to(self.device) for a in answers]

            # 构建交错序列：答案1 + 问题2 + 答案2 + 问题3...
            cur_id = []
            cur_target = []
            for i in range(len(questions)):
                cur_id.append(answers[i].input_ids)  # 答案token
                cur_target.append(answers[i].input_ids)  # 答案部分计算损失
                cur_id.append(questions[i].input_ids)  # 问题token
                cur_target.append(torch.ones_like(questions[i].input_ids) * -100)  # 问题部分不计算损失

            # 添加最后一个答案
            cur_id.append(answers[-1].input_ids)
            cur_target.append(answers[-1].input_ids)

            # 拼接为单个序列
            cur_id = torch.cat(cur_id, dim=1)
            cur_target = torch.cat(cur_target, dim=1)
            to_regress_token_ids_list.append(cur_id)
            targets_list.append(cur_target)

        # 填充到统一长度
        max_len = min(max([target.shape[1] for target in targets_list]), self.max_txt_len)
        to_regress_token_ids = torch.ones([batch_size, max_len],
                                          dtype=cur_id.dtype, device=self.device) * self.llama_tokenizer.pad_token_id
        targets = torch.ones([batch_size, max_len],
                             dtype=cur_id.dtype, device=self.device) * -100

        # 复制数据到填充后的tensor
        for batch_idx in range(batch_size):
            cur_len = to_regress_token_ids_list[batch_idx].shape[1]
            to_regress_token_ids[batch_idx, :cur_len] = to_regress_token_ids_list[batch_idx][0, :max_len]
            targets[batch_idx, :cur_len] = targets_list[batch_idx][0, :max_len]

        # 构建attention mask（填充位置为0）
        to_regress_token_attn = (to_regress_token_ids != self.llama_tokenizer.pad_token_id).to(torch.int)

        return to_regress_token_ids, to_regress_token_attn, targets

    def preparing_embedding(self, samples):
        """
        准备训练所需的embedding和目标。
        处理多种数据格式：单轮对话、多轮对话、视频等。

        参数:
            samples: 数据批次，包含image、instruction_input、answer等键

        返回:
            cond_embeds: 条件embedding（上下文）
            cond_atts: 条件attention mask
            regress_embeds: 回归目标embedding（答案）
            regress_atts: 回归目标attention mask
            part_targets: 部分训练目标
        """
        ### prepare input tokens
        if 'image' in samples:
            # 编码图像
            img_embeds, img_atts = self.encode_img(samples["image"])
        else:
            img_embeds = img_atts = None

        # 处理多轮对话数据集
        if 'conv_q' in samples:
            conv_q, conv_a = samples['conv_q'], samples['conv_a']

            connect_sym = samples['connect_sym'][0]  # 连接符（如"###"）
            conv_q = [q.split(connect_sym) for q in conv_q]
            conv_a = [a.split(connect_sym) for a in conv_a]

            # 格式化提示词
            conv_q = [[self.prompt_template.format(item) for item in items] for items in conv_q]

            # 包装第一轮问题和图像
            cond_embeds, cond_atts = self.prompt_wrap(img_embeds, img_atts, [q[0] for q in conv_q])

            # Tokenize对话并构建训练目标
            regress_token_ids, regress_atts, part_targets = self.tokenize_conversation(conv_q, conv_a)

        # 处理单轮指令数据集
        else:
            # 获取指令文本
            if "instruction_input" in samples:
                instruction = samples["instruction_input"]
            elif self.prompt_list:
                instruction = random.choice(self.prompt_list)  # 训练时随机选择模板
            else:
                instruction = None

            # 应用聊天模板
            if hasattr(self, 'chat_template') and self.chat_template:
                instruction = [self.prompt_template.format(instruct) for instruct in instruction]

            # 处理视频等变长输入
            if 'length' in samples:
                bsz, pn, hs = img_embeds.shape
                img_embeds = img_embeds.reshape(len(samples['image']), -1, pn, hs)
                cond_embeds, cond_atts = self.prompt_wrap(img_embeds, img_atts, instruction, samples['length'])
            else:
                # 包装条件和图像
                cond_embeds, cond_atts = self.prompt_wrap(img_embeds, img_atts, instruction)

            ### prepare target tokens
            self.llama_tokenizer.padding_side = "right"

            # 答案+结束符号
            text = [t + self.end_sym for t in samples["answer"]]

            # Tokenize答案
            regress_tokens = self.llama_tokenizer(
                text,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                add_special_tokens=False
            ).to(self.device)

            regress_token_ids = regress_tokens.input_ids
            regress_atts = regress_tokens.attention_mask

            # 构建训练目标（填充位置为-100，不计算损失）
            part_targets = regress_token_ids.masked_fill(
                regress_token_ids == self.llama_tokenizer.pad_token_id, -100
            )

        # 将答案token转换为embedding
        regress_embeds = self.embed_tokens(regress_token_ids)

        return cond_embeds, cond_atts, regress_embeds, regress_atts, part_targets

    def forward(self, samples, reduction='mean'):
        """
        模型前向传播（训练用）。
        计算语言建模损失，只回归答案部分。

        参数:
            samples: 数据批次
            reduction: 损失聚合方式

        返回:
            dict: 包含loss的字典
        """
        # 准备embedding和目标
        cond_embeds, cond_atts, regress_embeds, regress_atts, part_targets = \
            self.preparing_embedding(samples)

        # 拼接条件（输入）和回归目标（输出）
        inputs_embeds, attention_mask, input_lens = \
            self.concat_emb_input_output(cond_embeds, cond_atts, regress_embeds, regress_atts)

        # 添加BOS token embedding
        bos = torch.ones_like(part_targets[:, :1]) * self.llama_tokenizer.bos_token_id
        bos_embeds = self.embed_tokens(bos)
        bos_atts = cond_atts[:, :1]

        # 在序列开头拼接BOS
        inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=1)
        attention_mask = torch.cat([bos_atts, attention_mask], dim=1)

        # 初始化完整目标（全为-100，表示不计算损失）
        targets = torch.ones([inputs_embeds.shape[0], inputs_embeds.shape[1]],
                             dtype=torch.long).to(self.device).fill_(-100)

        # 将答案部分的目标填入真实token ID（这些位置计算损失）
        for i, target in enumerate(part_targets):
            targets[i, input_lens[i] + 1:input_lens[i] + len(target) + 1] = target  # +1 for bos

        # 前向传播计算损失（在自动混合精度上下文中）
        with self.maybe_autocast():
            outputs = self.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=targets,  # 提供目标，自动计算交叉熵损失
                reduction=reduction
            )
        loss = outputs.loss

        return {"loss": loss}

    def embed_tokens(self, token_ids):
        """
        将token IDs转换为embedding向量。
        处理LoRA包装和非包装两种情况。

        参数:
            token_ids: token ID张量

        返回:
            embeds: embedding张量 [batch, seq_len, hidden_dim]
        """
        # LoRA包装模型的路径更深
        if hasattr(self.llama_model.base_model, 'model'):  # LoRA包装模型
            embeds = self.llama_model.base_model.model.model.embed_tokens(token_ids)
        else:  # 普通模型
            embeds = self.llama_model.base_model.embed_tokens(token_ids)
        return embeds

    @torch.no_grad()
    def generate(
            self,
            images,
            texts,
            num_beams=1,
            max_new_tokens=20,
            min_length=1,
            top_p=0.9,
            repetition_penalty=1,
            length_penalty=1,
            temperature=1,
            do_sample=False,
            stop_words_ids=[2],
    ):
        '''
            生成函数（测试用），用于从图像和文本生成答案。
            支持batch推理和各种解码策略。
        '''
        # 创建停止条件（遇到特定token停止生成）
        stopping_criteria = StoppingCriteriaList([StoppingCriteriaSub(
            stops=[torch.tensor([i]).to(self.device) for i in stop_words_ids])])

        # 1. 编码图像
        img_embeds, atts_img = self.encode_img(images.to(self.device))
        image_lists = [[image_emb[None]] for image_emb in img_embeds]

        # 2. 为每个样本构建多模态embedding
        batch_embs = [self.get_context_emb(text, img_list) for text, img_list in zip(texts, image_lists)]

        # 3. 批量填充（右对齐）
        batch_size = len(batch_embs)
        max_len = max([emb.shape[1] for emb in batch_embs])
        emb_dim = batch_embs[0].shape[2]
        dtype = batch_embs[0].dtype
        device = batch_embs[0].device

        embs = torch.zeros([batch_size, max_len, emb_dim], dtype=dtype, device=device)
        attn_mask = torch.zeros([batch_size, max_len], dtype=torch.int, device=device)
        for i, emb in enumerate(batch_embs):
            emb_len = emb.shape[1]
            embs[i, -emb_len:] = emb[0]  # 右对齐放置
            attn_mask[i, -emb_len:] = 1  # 有效位置mask为1

        # 4. LLaMA自回归生成
        with self.maybe_autocast():
            outputs = self.llama_model.generate(
                inputs_embeds=embs,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,  # 最多生成新token数
                num_beams=num_beams,  # beam search束宽
                length_penalty=length_penalty,  # 长度惩罚
                temperature=temperature,  # 采样温度
                do_sample=do_sample,  # 是否采样
                min_length=min_length,  # 最小长度
                top_p=top_p,  # nucleus sampling
                repetition_penalty=repetition_penalty,  # 重复惩罚
                # stopping_criteria=stopping_criteria,  # 停止条件（注释掉了）
            )

        # 5. 解码和后处理
        answers = []
        for output_token in outputs:  # 遍历每个生成的序列
            if output_token[0] == 0:  # 移除BOS标记
                output_token = output_token[1:]

            # 解码为文本
            output_texts = self.llama_tokenizer.decode(output_token, skip_special_tokens=True)

            # 后处理：移除停止符、系统标记
            output_texts = output_texts.split('</s>')[0]  # 移除停止标记</s>
            output_texts = output_texts.replace("<s>", "")
            output_texts = output_texts.split(r'[/INST]')[-1].strip()  # 提取助手回复部分

            answers.append(output_texts)

        return answers

    @torch.no_grad()
    def multi_select(self, images, texts, answers, num_cand=None):
        """
        多选题评估：对每个候选答案计算损失，选择损失最小的作为预测。

        参数:
            images: 输入图像
            texts: 问题文本
            answers: 候选答案列表
            num_cand: 每个样本的有效候选数（可变长度）

        返回:
            output_class_ranks: 候选答案的排序（按损失从小到大）
        """
        all_losses = []
        for answer in answers:
            # 构建样本：图像+问题+候选答案
            choice_samples = {
                'image': images,
                'instruction_input': texts,
                'answer': answer
            }
            # 前向传播计算损失（不聚合）
            loss = self.forward(choice_samples, reduction='none')['loss'].reshape(-1, 1)
            all_losses.append(loss)
            torch.cuda.empty_cache()  # 清理缓存防止OOM

        # 拼接所有候选损失 [batch, num_cand]
        all_losses = torch.cat(all_losses, dim=-1)

        # 处理可变长度：无效候选填充大损失值
        if num_cand is not None:
            for i in range(all_losses.shape[0]):
                all_losses[i, num_cand[i]:] = 9999

        # 排序：损失越小表示越可能是正确答案
        output_class_ranks = torch.argsort(all_losses, dim=-1)
        return output_class_ranks.tolist()


"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause 
"""

import os
import logging
import contextlib

from omegaconf import OmegaConf
import numpy as np
import torch
import torch.nn as nn
from transformers import LlamaTokenizer
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from minigpt4.common.dist_utils import download_cached_file
from minigpt4.common.utils import get_abs_path, is_url
from minigpt4.models.minigpt4 import create_eva_vit_g
from minigpt4.models.minigpt4 import LlamaForCausalLM


class BaseModel(nn.Module):
    """Base class for models."""

    def __init__(self):
        super().__init__()

    @property
    def device(self):
        """返回模型参数所在设备（最后一个参数）"""
        return list(self.parameters())[-1].device

    def load_checkpoint(self, url_or_filename):
        """
        从URL或本地文件加载微调后的检查点。
        key不匹配时会报告缺失/额外key。
        """
        if is_url(url_or_filename):
            cached_file = download_cached_file(
                url_or_filename, check_hash=False, progress=True
            )
            checkpoint = torch.load(cached_file, map_location="cpu")
        elif os.path.isfile(url_or_filename):
            checkpoint = torch.load(url_or_filename, map_location="cpu")
        else:
            raise RuntimeError("checkpoint url or path is invalid")

        if "model" in checkpoint.keys():
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        # 加载权重，允许部分key不匹配（如分类头）
        msg = self.load_state_dict(state_dict, strict=False)

        logging.info("Missing keys {}".format(msg.missing_keys))
        logging.info("load checkpoint from %s" % url_or_filename)

        return msg

    @classmethod
    def from_pretrained(cls, model_type):
        """
        从默认配置文件构建预训练模型。

        参数:
            model_type: 模型类型，指定架构和检查点

        返回:
            model: 预训练或微调后的模型
        """
        model_cfg = OmegaConf.load(cls.default_config_path(model_type)).model
        model = cls.from_config(model_cfg)

        return model

    @classmethod
    def default_config_path(cls, model_type):
        assert (
                model_type in cls.PRETRAINED_MODEL_CONFIG_DICT
        ), "Unknown model type {}".format(model_type)
        return get_abs_path(cls.PRETRAINED_MODEL_CONFIG_DICT[model_type])

    def load_checkpoint_from_config(self, cfg, **kwargs):
        """
        根据配置文件加载检查点。
        load_finetuned=True: 加载微调模型
        load_finetuned=False: 加载预训练模型
        """
        load_finetuned = cfg.get("load_finetuned", True)
        if load_finetuned:
            finetune_path = cfg.get("finetuned", None)
            assert (
                    finetune_path is not None
            ), "Found load_finetuned is True, but finetune_path is None."
            self.load_checkpoint(url_or_filename=finetune_path)
        else:
            # 加载预训练权重（用于从头微调）
            pretrain_path = cfg.get("pretrained", None)
            assert "Found load_finetuned is False, but pretrain_path is None."
            self.load_from_pretrained(url_or_filename=pretrain_path, **kwargs)

    def before_evaluation(self, **kwargs):
        """评估前钩子函数（子类可重写）"""
        pass

    def show_n_params(self, return_str=True):
        """统计模型参数量，返回人类可读格式（M/1e6或K/1e3）"""
        tot = 0
        for p in self.parameters():
            w = 1
            for x in p.shape:
                w *= x
            tot += w
        if return_str:
            if tot >= 1e6:
                return "{:.1f}M".format(tot / 1e6)
            else:
                return "{:.1f}K".format(tot / 1e3)
        else:
            return tot

    def maybe_autocast(self, dtype=torch.float16):
        """
        自动混合精度上下文管理器。
        CPU上不使用，GPU上使用指定dtype（默认float16）。
        """
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    @classmethod
    def init_vision_encoder(
            cls, model_name, img_size, drop_path_rate, use_grad_checkpoint, precision, freeze
    ):
        """初始化视觉编码器（EVA-CLIP ViT）"""
        logging.info('Loading VIT')

        assert model_name == "eva_clip_g", "vit model must be eva_clip_g for current version of MiniGPT-4"
        if not freeze:
            precision = "fp32"  # 训练时必须用fp32

        # 创建视觉编码器
        visual_encoder = create_eva_vit_g(
            img_size, drop_path_rate, use_grad_checkpoint, precision
        )

        # 层归一化
        ln_vision = LayerNorm(visual_encoder.num_features)

        # 冻结视觉编码器（通常只训练投影层和LLM）
        if freeze:
            for name, param in visual_encoder.named_parameters():
                param.requires_grad = False
            visual_encoder = visual_encoder.eval()
            visual_encoder.train = disabled_train
            for name, param in ln_vision.named_parameters():
                param.requires_grad = False
            ln_vision = ln_vision.eval()
            ln_vision.train = disabled_train
            logging.info("freeze vision encoder")

        logging.info('Loading VIT Done')
        return visual_encoder, ln_vision

    def init_llm(cls, llama_model_path, low_resource=False, low_res_device=0, lora_r=0,
                 lora_target_modules=["q_proj", "v_proj"], **lora_kargs):
        """初始化LLaMA模型和分词器"""
        logging.info('Loading LLAMA')

        # 加载分词器
        llama_tokenizer = LlamaTokenizer.from_pretrained(llama_model_path, use_fast=False)
        llama_tokenizer.pad_token = "$$"  # 设置pad token

        # 低资源模式：8bit量化+CPU卸载
        if low_resource:
            llama_model = LlamaForCausalLM.from_pretrained(
                llama_model_path,
                torch_dtype=torch.float16,
                load_in_8bit=True,
                device_map={'': low_res_device}
            )
        else:
            llama_model = LlamaForCausalLM.from_pretrained(
                llama_model_path,
                torch_dtype=torch.float16,
            )

        # 加载LoRA配置（用于高效微调）
        if lora_r > 0:
            llama_model = prepare_model_for_kbit_training(llama_model)
            loraconfig = LoraConfig(
                r=lora_r,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=lora_target_modules,
                **lora_kargs
            )
            llama_model = get_peft_model(llama_model, loraconfig)

            llama_model.print_trainable_parameters()

        else:
            # 冻结LLaMA参数（只训练投影层）
            for name, param in llama_model.named_parameters():
                param.requires_grad = False
        logging.info('Loading LLAMA Done')
        return llama_model, llama_tokenizer

    def load_from_pretrained(self, url_or_filename):
        """从URL或本地文件加载预训练权重"""
        if is_url(url_or_filename):
            cached_file = download_cached_file(
                url_or_filename, check_hash=False, progress=True
            )
            checkpoint = torch.load(cached_file, map_location="cpu")
        elif os.path.isfile(url_or_filename):
            checkpoint = torch.load(url_or_filename, map_location="cpu")
        else:
            raise RuntimeError("checkpoint url or path is invalid")

        state_dict = checkpoint["model"]

        # 加载权重，允许不匹配
        msg = self.load_state_dict(state_dict, strict=False)

        # logging.info("Missing keys {}".format(msg.missing_keys))
        logging.info("load checkpoint from %s" % url_or_filename)

        return msg


def disabled_train(self, mode=True):
    """覆盖model.train()，冻结时防止意外启用训练模式"""
    return self


class LayerNorm(nn.LayerNorm):
    """覆盖PyTorch LayerNorm以支持fp16（防止溢出）"""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        # 在float32下计算归一化，再转回原精度
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)