import os
import sys
import inspect

import json
import torch
import logging
import numpy as np
from copy import deepcopy
from tqdm import tqdm
import cv2

logging.getLogger().setLevel(logging.INFO)


class HalluEdit():
    """
    HalluEdit: 用于编辑多模态大语言模型以减少幻觉的类。
    核心思想是通过对比正负样本的隐藏状态差异，构建幻觉子空间，然后投影模型权重到该子空间的正交补空间。
    """

    def __init__(self, model, ebd='mean', centering=False, top_k_ranks=2, edit_layer_range=None, random_dps=True,
                 alpha=1):
        """
        初始化 HalluEdit 对象。

        参数:
            model: 要编辑的多模态模型实例（如MiniGPT4）
            ebd: 句子嵌入方式 ('mean'=平均池化, 'last'=最后token, 'mlp_residual'=MLP残差)
            centering: 是否对偏好样本进行中心化处理（移除第一主成分）
            top_k_ranks: 构建幻觉子空间时使用的顶部奇异值数量
            edit_layer_range: 要编辑的模型层索引范围，None表示所有层
            random_dps: 是否使用随机数据增强（未在代码中实现）
            alpha: 中心化时的投影强度系数（0=不移除，1=完全移除）
        """
        # 保存模型引用并设置为评估模式（关闭dropout等）
        self.model = model
        self.model.model.eval()
        self.tokenizer = model.tokenizer

        self.alpha = alpha  # 中心化投影的强度系数

        # 获取模型配置（处理不同模型结构的兼容性）
        model_config = getattr(model, 'model', None) and getattr(model.model, 'config', None)

        if model_config:  # 如果是标准HuggingFace模型结构
            model_type = getattr(model_config, 'model_type', None)
            self.D = model.model.config.hidden_size  # 隐藏层维度（LLaMA-7B为4096）
            self.num_layers = model.model.config.num_hidden_layers  # Transformer层数（LLaMA-7B为32）
            self.E = model.model.lm_head  # 语言模型头（用于词汇投影）
            self.lm_sep_idx = 2  # 层索引在state_dict键名中的位置
            # print(f'self.model_name is {model_type}')

        else:  # 如果是自定义模型结构（如MiniGPT4）
            self.D = model.num_lm_hidden_size
            self.num_layers = model.num_lm_layers
            self.E = model.lm_head
            # 为特定模型调整层索引位置
            if model.args.model_name == ('MiniGPT4' or 'LLaVA-7B-HF'):
                self.lm_sep_idx = 3
            else:
                self.lm_sep_idx = 2

        print(f'args.model_name is {model.args.model_name}')

        self.ebd = ebd
        self.random_dps = random_dps
        self.centering = centering
        self.top_k_ranks = top_k_ranks

        # 设置需要编辑的层范围（默认为所有层）
        if edit_layer_range is None:
            self.edit_layer_range = np.arange(self.num_layers)
        else:
            self.edit_layer_range = edit_layer_range

        # 创建日志文件（用于记录投影词汇分析）
        self.f = open(f'logit_lens_test_{model.args.model_name}.txt', 'w')

    @staticmethod
    def project_into_vocabluary(vector, E, tokenizer, top_k=20, bottom_k=-1):
        """
        将向量投影到词汇表空间并返回最相关的token（用于调试和可视化）。
        这帮助我们理解某个方向向量在词汇表中的语义含义。

        参数:
            vector: D维方向向量（如奇异向量）
            E: 语言模型嵌入矩阵或lm_head层
            tokenizer: 分词器
            top_k: 返回最相关的top_k个token
            bottom_k: 返回最不相关的bottom_k个token（-1表示不返回）

        返回:
            解码后的token字符串列表
        """
        # 确保向量在GPU且为float32精度
        vector = vector.to(torch.float32).to('cuda')
        E = E.to(torch.float32).to('cuda')

        # 计算与词汇表中每个token嵌入的相似度得分
        # vocab_ranking = torch.matmul(E, vector)     # (V,)
        vocab_ranking = E(vector)  # (V,) - 通过lm_head计算logits

        # 按得分降序排列token ID
        sorted_token_ids = np.argsort(vocab_ranking.detach().cpu().numpy())[::-1]  # Descending order

        # 根据参数返回top_k或bottom_k token
        if bottom_k == -1:
            # 解码top_k个最相关的token
            sorted_tokens = [tokenizer.decode(x).strip() for x in sorted_token_ids[:top_k]]
            logging.debug([(sorted_token_ids[i], sorted_tokens[i], vocab_ranking[sorted_token_ids[i]].item()) for i in
                           range(top_k)])
        else:
            # 解码bottom_k个最不相关的token（从低到高排序）
            sorted_tokens = [tokenizer.decode(x).strip() for x in sorted_token_ids[-bottom_k:][::-1]]
        return sorted_tokens

    def _get_hidden_sentence_embeddings(self, data):
        """
        从数据集中提取所有样本的隐藏层句子嵌入。
        这是整个编辑流程中计算最耗时的步骤，涉及多次模型前向传播。

        参数:
            data: 样本列表，每个样本是包含'img_path', 'question', 'answer'的字典

        返回:
            hidden_sent_embs: 形状为[32, N, 4096]的张量
              - 32: Transformer层数
              - N: 样本数量
              - 4096: 隐藏层维度
        """
        hidden_sent_embs = []  # 临时存储每个样本的特征

        # 遍历数据集中的所有样本（tqdm显示进度条）
        for ins in tqdm(data):
            # 读取并预处理图像
            image = cv2.imread(ins['img_path'])
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 提取文本信息
            prompt = ins['question']
            answer = ins['answer']

            # 根据配置选择不同的嵌入提取策略
            if self.ebd == 'mean':
                # 获取模型的完整输出（包含所有隐藏层）
                outputs, _ = self.model._basic_forward(image, prompt, answer, return_dict=True)

                # 提取32层Transformer的隐藏状态并去除batch维度
                # outputs.hidden_states是tuple，每个元素形状为[1, seq_len, 4096]
                hidden_states = torch.stack(outputs.hidden_states)[1:, 0]  # [32, seq_len, 4096]

                # 在seq_len维度上取平均，得到句子级嵌入
                hidden_sent_embs.append(hidden_states.mean(1).cpu())  # [32, 4096]

            elif self.ebd == 'last':
                outputs, _ = self.model._basic_forward(image, prompt, answer, return_dict=True)
                hidden_states = torch.stack(outputs.hidden_states)[1:, 0]  # [32, seq_len, 4096]

                # 只取序列最后一个token的隐藏状态（通常被认为包含全局信息）
                hidden_sent_embs.append(hidden_states[:, -1].cpu())  # last token, [32, 4096]

            elif self.ebd == 'mlp_residual':
                # 通过专门的激活值提取方法获取MLP残差流
                # mlp_residual形状为[32, seq_len, 4096]
                _, mlp_residual, _, _, _, _ = self.model.get_activations(image, prompt, answer)

                # 取最后一个token的MLP残差
                hidden_sent_embs.append(mlp_residual[:, -1].cpu())  # last token, [32, 4096]
            else:
                raise NotImplementedError

        # 将所有样本的特征堆叠并调整维度顺序
        # torch.stack后: [N, 32, 4096]
        # permute后: [32, N, 4096] - 符合下游处理的维度要求
        hidden_sent_embs = torch.stack(hidden_sent_embs).permute(1, 0, 2)  # [32, N, 4096]
        return hidden_sent_embs

    def _get_difference_matrix(self, pos_data, neg_data):
        """
        计算正负样本对的差异矩阵，并进行可选的中心化处理。
        这是HalluEdit算法中最核心的数学步骤，通过对比学习识别幻觉方向。

        参数:
            pos_data: 正样本数据（期望的正确输出）
            neg_data: 负样本数据（包含幻觉的输出）

        返回:
            difference_matrix: 差异矩阵，形状为(L, N, D)
              - L: 层数
              - N: 样本对数量
              - D: 特征维度
        """
        # 根据输入类型选择处理方式：如果是list（原始数据）则计算嵌入，否则直接重排维度
        # non_preferred = 正样本，preferred = 负样本（命名与论文保持一致）
        non_preferred_sent_embs = self._get_hidden_sentence_embeddings(pos_data) if isinstance(pos_data,
                                                                                               list) else pos_data.permute(
            1, 0, 2)  # (L, N, D)
        preferred_sent_embs = self._get_hidden_sentence_embeddings(neg_data) if isinstance(neg_data,
                                                                                           list) else neg_data.permute(
            1, 0, 2)  # (L, N, D)

        # 计算差异矩阵：负样本减去正样本，再除以2进行缩放
        # 结果表示从"好"到"坏"的方向向量
        difference_matrix = (preferred_sent_embs - non_preferred_sent_embs) / 2  # (L, N, D)

        logging.info('Difference matrix calculated.')
        del non_preferred_sent_embs  # 释放内存，后续不再需要

        # 如果启用中心化，移除偏好样本中的第一主成分
        # 目的是避免编辑影响模型的通用语言能力（如语法、常见词）
        if self.centering:
            logging.info('Centering: Removing first singular vector from preference matrix.')

            # 逐层处理，因为每层的主成分不同
            for layer_num in range(difference_matrix.shape[0]):
                d = difference_matrix[layer_num].to(torch.float32)  # 当前层的差异向量
                pref = deepcopy(preferred_sent_embs[layer_num].to(torch.float32))  # 当前层的负样本嵌入

                # 对负样本嵌入进行SVD分解，提取主成分方向
                u, s, vt = torch.linalg.svd(pref, full_matrices=False)  # (N, D) -> (N, N), (N,), (N, D)

                # 第一右奇异向量vt[0]表示数据方差最大的方向（通常是通用语言方向）
                projection_vector = vt[0].unsqueeze(dim=-1)  # (D, 1)

                # 投影到词汇表并记录，用于调试（查看这个方向对应哪些词）
                sorted_tokens = self.project_into_vocabluary(projection_vector.squeeze(), self.E.cpu(), self.tokenizer,
                                                             top_k=10)
                self.f.write(f'Layer {layer_num} - mu: {" | ".join([x for x in sorted_tokens])}\n')

                # 构建投影矩阵P = v·vᵀ，将任意向量投影到主成分方向
                P = projection_vector @ projection_vector.T  # (D, D)
                I = torch.eye(projection_vector.shape[0]).to(pref.device)  # 单位矩阵 (D, D)

                # 将差异向量投影到主成分的正交补空间（即移除主成分影响）
                # I - αP 是正交补空间的投影算子
                d = d @ (I - self.alpha * P)  # (N, D) @ (D, D) -> (N, D) alpha
                difference_matrix[layer_num] = d.to(difference_matrix[layer_num].dtype)  # 更新回原矩阵

        return difference_matrix

    def get_edit_features(self, pos_data, neg_data):
        """
        将差异矩阵映射到模型的具体权重键（key）上。
        识别出哪些权重层需要编辑，并为其分配对应的差异向量。

        参数:
            pos_data: 正样本数据
            neg_data: 负样本数据

        返回:
            edit_features: 字典，键为权重名，值为对应的差异矩阵层
        """
        # 获取差异矩阵 (L, N, D)
        difference_matrix = self._get_difference_matrix(pos_data, neg_data)
        edit_features = {}

        # 遍历模型的所有权重参数
        for key in self.model.model.state_dict():
            # 根据模型类型选择需要编辑的MLP权重层
            if self.model.args.model_name == 'MiniGPT4':
                # MiniGPT4的MLP权重命名格式: 'llama_model.model.layers.2.mlp.down_proj.weight'
                if (
                        'weight' in key
                        and 'mlp' in key
                        and '_format' not in key  # 跳过量化格式的键
                        and not 'visual_encoder' in key  # 跳过视觉编码器
                        and not 'gate_proj' in key  # 只编辑down_proj（值矩阵）
                        and not 'up_proj' in key  # 跳过up_proj（键矩阵）
                ):
                    layer_num = int(key.split('.')[self.lm_sep_idx])  # 提取层号
                    edit_features[key] = difference_matrix[layer_num]  # 分配对应的差异矩阵层

            elif self.model.args.model_name == 'Qwen_VL_Chat':
                # Qwen的MLP权重命名格式不同，只编辑c_proj
                if (
                        'mlp.c_proj.weight' in key
                        and not 'visual' in key  # 跳过视觉部分
                ):
                    layer_num = int(key.split('.')[self.lm_sep_idx])
                    edit_features[key] = difference_matrix[layer_num]

            elif self.model.args.model_name == 'mPLUG_Owl2':
                # mPLUG_Owl2的权重筛选条件
                if (
                        'weight' in key
                        and 'mlp' in key
                        and not 'vision' in key
                        and not 'gate_proj' in key
                        and not 'up_proj' in key
                        and not 'visual' in key  # owl2的额外过滤
                ):
                    layer_num = int(key.split('.')[self.lm_sep_idx])
                    edit_features[key] = difference_matrix[layer_num]

            else:  # 默认的LLaVA等模型
                # 筛选MLP的down_proj权重
                if (
                        'weight' in key
                        and 'mlp' in key
                        and not 'vision_tower' in key  # 跳过视觉塔
                        and not 'gate_proj' in key
                        and not 'up_proj' in key
                ):
                    layer_num = int(
                        key.split('.')[self.lm_sep_idx])  # 格式: 'language_model.model.layers.0.mlp.down_proj.weight'
                    edit_features[key] = difference_matrix[layer_num]

        return edit_features

    def svd_on_edit_features(self, edit_features):
        """
        对编辑特征进行奇异值分解（SVD）。
        分解差异矩阵以获得奇异向量，这些向量定义了幻觉子空间的基。

        参数:
            edit_features: 编辑特征字典，键为权重名，值为差异矩阵

        返回:
            svd: 字典，键为权重名，值为包含'u', 's', 'v'的字典
        """
        # Key(D, 4D) -> U(D, D) S(D) V^T(D, 4D)
        # Value(4D, D) -> U(4D, D) S(4D) V^T(D, D)
        # x_l (N, D) -> U(N, N); S(N,); V^T(N, D)

        # Note: v @ v.T is not numerically I, but plotting it as a heatmap shows that it is close to I.

        svd = {}
        for key in edit_features:
            logging.debug(f'Calculating SVD for: {key}')
            M = edit_features[key].to(torch.float32)  # SVD要求float32精度
            u, s, vt = torch.linalg.svd(M.cuda(), full_matrices=False)  # 瘦SVD，vt是V的转置
            # 保存分解结果到CPU内存
            svd[key] = {'u': u.cpu(), 's': s.cpu(), 'v': vt.T.cpu()}
        logging.info('SVD of Edit_Features calculated.')
        return svd

    def find_p_hallu(self, svd, rank_range=20):
        """
        构建幻觉子空间投影矩阵P_hallu。
        通过将选定的奇异向量做外积并求和，得到投影到幻觉子空间的算子。

        参数:
            svd: SVD分解结果字典
            rank_range: 使用的奇异值范围

        返回:
            hallu_subspace: 字典，键为权重名，值为P_hallu矩阵 (D, D)
        """
        hallu_subspace = {}

        for key in svd.keys():
            # 从权重名中提取层号
            layer_num = int(key.split('.')[self.lm_sep_idx])  # 格式: 'language_model.model.layers.0.mlp.up_proj.weight'

            # 如果该层不在编辑范围内则跳过
            if layer_num not in self.edit_layer_range:
                logging.info(f'Skipping layer {layer_num}')
                continue

            self.f.write(f'Calculating hallu subspace for: {key}\n')
            logging.info(f'Calculating hallu subspace for: {key}')

            singular_vectors = svd[key]['v']  # (D, N): N个(D,)维奇异向量
            # singular_list.append(singular_vectors)

            # 默认选择前top_k_ranks个奇异向量（通常为[0,1]）
            hallu_rank_list = np.arange(self.top_k_ranks)  # [0, 1] by default

            # 通过外积求和构建投影矩阵
            # P_hallu = Σ(v_i @ v_iᵀ)，将向量投影到幻觉子空间
            p_hallu = torch.zeros(self.D, self.D)
            for r in hallu_rank_list:
                singular_vector = singular_vectors[:, r].unsqueeze(dim=1)  # (D, 1)
                p_hallu += singular_vector @ singular_vector.T  # (D, 1) @ (1, D) -> (D, D)

                # 记录该奇异向量对应的top tokens，用于分析幻觉语义
                sorted_tokens = self.project_into_vocabluary(singular_vector.squeeze(), self.E.cpu(), self.tokenizer,
                                                             top_k=10)
                self.f.write(f'Layer {layer_num} - rank{r}: {" | ".join([x for x in sorted_tokens])}\n')

            hallu_subspace[key] = p_hallu  # 保存该层的幻觉投影矩阵

        # singular_tensor = torch.stack([sv.clone().detach() for sv in singular_list])
        # torch.save(singular_tensor, 'singular_lure_layers16-32.pkl')
        logging.info('Hallu subspace calculated.')
        return hallu_subspace

    def edit_model(self, hallu_subspace, edit_keys=True, edit_values=True, layer_range=None):
        """
        实际修改模型权重。
        通过将权重矩阵投影到幻觉子空间的正交补空间（Null Space）来消除幻觉能力。

        参数:
            hallu_subspace: 幻觉子空间投影矩阵字典
            edit_keys: 是否编辑键矩阵（up_proj）
            edit_values: 是否编辑值矩阵（down_proj）
            layer_range: 要编辑的层范围

        返回:
            model: 编辑后的模型
        """
        assert edit_keys or edit_values, 'At least one of edit_keys or edit_values should be True'
        logging.info(f'Editing keys: {edit_keys}, Editing values: {edit_values}.')

        if layer_range is None:
            layer_range = np.arange(self.num_layers)
        logging.info(f'Editing layers: {layer_range}')

        # 获取模型当前权重状态字典
        edited_state_dict = self.model.model.state_dict()

        # 遍历所有权重参数
        for key in edited_state_dict:
            # 只编辑在hallu_subspace中有投影矩阵的权重
            if key in hallu_subspace:
                layer_num = int(key.split('.')[self.lm_sep_idx])

                # 检查该层是否在指定编辑范围内
                if layer_num in layer_range:
                    logging.info(f'Editing: {key}')
                    logging.info(f'Module {key}: P_hallu mean: {hallu_subspace[key].mean()}.')

                    # 构建正交补空间投影矩阵：Null_space = I - P_hallu
                    # 这将投影到幻觉子空间的正交空间（保留非幻觉能力）
                    Null_space = torch.eye(self.D) - hallu_subspace[key]

                    # 将Null_space转移到正确的设备和数据类型
                    if self.model.args.model_name == 'MiniGPT4':
                        Null_space = Null_space.to(edited_state_dict[key].device).to(self.model.model.llama_model.dtype)
                    else:
                        Null_space = Null_space.to(edited_state_dict[key].device).to(self.model.model.dtype)

                    # 获取权重并转置（线性代数运算需要）
                    weight = edited_state_dict[key]
                    weight = weight.T  # 形状: (D, 4D) for up_proj, (4D, D) for down_proj

                    # 根据权重类型应用不同的投影方式
                    if edit_keys and 'up_proj' in key:
                        # 键矩阵: Null_space @ weight
                        # (D, D) @ (D, 4D) -> (D, 4D)
                        # 将输入投影到正交补空间后再变换到更高维
                        modified_weight = Null_space @ weight
                    elif edit_values and 'down_proj' in key:
                        # 值矩阵: weight @ Null_space
                        # (4D, D) @ (D, D) -> (4D, D)
                        # 从高维投影回正交补空间
                        modified_weight = weight @ Null_space
                    elif 'c_proj' in key:  # Qwen_VL_Chat的特殊情况
                        print('c_proj')
                        modified_weight = weight @ Null_space
                    else:
                        print('no modified_weight')
                        continue

                    # 检查权重是否真的被修改了（防止意外）
                    if torch.allclose(weight, modified_weight) and ('gate_proj' not in key):
                        logging.warning(f'Module {key} not edited after projection.')
                        print(f'Module {key} not edited after projection.')

                    # 转置回原始形状
                    modified_weight = modified_weight.T

                    # 更新状态字典，.contiguous()确保内存连续以便保存
                    edited_state_dict[key] = modified_weight.to('cuda').contiguous()

        # 将编辑后的权重加载回模型
        self.model.model.load_state_dict(edited_state_dict, assign=True)
        logging.info('Edited model created.')
        return self.model.model

    def setup_for_edits(self, pos_data, neg_data):
        """
        整合所有预处理步骤，为模型编辑做准备。
        这是一个完整的流水线，从原始数据到幻觉子空间。

        参数:
            pos_data: 正样本数据
            neg_data: 负样本数据
        """
        # 1. 获取编辑特征（差异矩阵）
        edit_features = self.get_edit_features(pos_data, neg_data)

        # 2. 对编辑特征进行SVD分解
        svd = self.svd_on_edit_features(edit_features)

        # 清理中间变量以释放内存
        del edit_features

        # 3. 构建幻觉子空间投影矩阵
        self.hallu_subspace = self.find_p_hallu(svd)

        # 清理SVD结果，只保留最终的投影矩阵
        del svd

        # 清空GPU缓存
        torch.cuda.empty_cache()

    def apply_edit_end_to_end(self, pos_data, neg_data, edit_keys=True, edit_values=True, layer_range=None):
        """
        端到端执行完整编辑流程（用户的主要接口）。

        参数:
            pos_data: 正样本数据
            neg_data: 负样本数据
            edit_keys: 是否编辑键矩阵
            edit_values: 是否编辑值矩阵
            layer_range: 要编辑的层范围

        返回:
            编辑后的模型
        """
        # 性能测量代码（已注释）
        # import time
        # import psutil
        # import pynvml
        # start_time = time.time()
        # before_memory = psutil.virtual_memory().used
        # pynvml.nvmlInit()
        # handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        # info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        # before_gpu_memory_used = info.used

        # 步骤1: 构建幻觉子空间
        self.setup_for_edits(pos_data, neg_data)

        # 步骤2: 应用编辑到模型权重
        edited_model = self.edit_model(self.hallu_subspace, edit_keys, edit_values, layer_range)

        # 清理GPU缓存
        torch.cuda.empty_cache()

        # 性能测量代码（已注释）
        # end_time = time.time()
        # time.sleep(1)
        # after_memory = psutil.virtual_memory().used
        # info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        # after_gpu_memory_used = info.used
        # print(f"Elapsed time: {end_time - start_time} seconds")
        # print(f"System Memory Used: {(after_memory - before_memory) / (1024 * 1024)} MB")
        # print(f"GPU Memory Used: {(after_gpu_memory_used - before_gpu_memory_used) / (1024 ** 2)} MB")

        return edited_model