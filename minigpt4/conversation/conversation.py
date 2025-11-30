import argparse
import time
from threading import Thread
from PIL import Image

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaTokenizer
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

import dataclasses
from enum import auto, Enum
from typing import List, Tuple, Any

from minigpt4.common.registry import registry


class SeparatorStyle(Enum):
    """Different separator style."""
    SINGLE = auto()
    TWO = auto()


@dataclasses.dataclass
class Conversation:
    """A class that keeps all conversation history."""
    system: str
    roles: List[str]
    messages: List[List[str]]
    offset: int
    # system_img: List[Image.Image] = []
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE
    sep: str = "###"
    sep2: str = None

    skip_next: bool = False
    conv_id: Any = None

    def get_prompt(self):
        if self.sep_style == SeparatorStyle.SINGLE:
            ret = self.system + self.sep
            for role, message in self.messages:
                if message:
                    ret += role + message + self.sep
                else:
                    ret += role
            return ret
        elif self.sep_style == SeparatorStyle.TWO:
            seps = [self.sep, self.sep2]
            ret = self.system + seps[0]
            for i, (role, message) in enumerate(self.messages):
                if message:
                    ret += role + message + seps[i % 2]
                else:
                    ret += role
            return ret
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

    def append_message(self, role, message):
        self.messages.append([role, message])

    def to_gradio_chatbot(self):
        ret = []
        for i, (role, msg) in enumerate(self.messages[self.offset:]):
            if i % 2 == 0:
                ret.append([msg, None])
            else:
                ret[-1][-1] = msg
        return ret

    def copy(self):
        return Conversation(
            system=self.system,
            # system_img=self.system_img,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2,
            conv_id=self.conv_id)

    def dict(self):
        return {
            "system": self.system,
            # "system_img": self.system_img,
            "roles": self.roles,
            "messages": self.messages,
            "offset": self.offset,
            "sep": self.sep,
            "sep2": self.sep2,
            "conv_id": self.conv_id,
        }


class StoppingCriteriaSub(StoppingCriteria):

    def __init__(self, stops=[], encounters=1):
        super().__init__()
        self.stops = stops

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        for stop in self.stops:
            if torch.all(input_ids[:, -len(stop):] == stop).item():
                return True

        return False


CONV_VISION_Vicuna0 = Conversation(
    system="Give the following image: <Img>ImageContent</Img>. "
           "You will be able to see the image once I provide it to you. Please answer my questions.",
    roles=("Human: ", "Assistant: "),
    messages=[],
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)

CONV_VISION_LLama2 = Conversation(
    system="Give the following image: <Img>ImageContent</Img>. "
           "You will be able to see the image once I provide it to you. Please answer my questions.",
    roles=("<s>[INST] ", " [/INST] "),
    messages=[],
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="",
)

CONV_VISION_minigptv2 = Conversation(
    system="",
    roles=("<s>[INST] ", " [/INST]"),
    messages=[],
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="",
)


class Chat:
    """
    Chat类：管理多模态对话的上下文和生成过程。
    负责处理图像上传、问题构建、答案生成等对话流程。
    """

    def __init__(self, model, vis_processor, device='cuda:0', stopping_criteria=None):
        """
        初始化对话管理器。

        参数:
            model: 多模态模型实例（如MiniGPT4）
            vis_processor: 图像预处理器（通常基于CLIP）
            device: 运行设备
            stopping_criteria: 停止生成的条件（如遇到特定token）
        """
        self.device = device
        self.model = model
        self.vis_processor = vis_processor

        # 设置停止条件：默认使用token 2（EOS）或传入自定义条件
        if stopping_criteria is not None:
            self.stopping_criteria = stopping_criteria
        else:
            stop_words_ids = [torch.tensor([2]).to(self.device)]  # token 2通常是EOS
            self.stopping_criteria = StoppingCriteriaList([StoppingCriteriaSub(stops=stop_words_ids)])

    def ask(self, text, conv):
        """
        向对话中添加用户问题。

        参数:
            text: 用户输入的文本问题
            conv: 对话状态对象（包含消息历史）

        逻辑:
            - 如果最后一条消息是图像（包含</Img>标记），则将问题追加到同一消息
            - 否则创建新的用户消息
        """
        # 检查最后一条消息是否是图像消息（避免图像和问题分离成两条）
        if len(conv.messages) > 0 and conv.messages[-1][0] == conv.roles[0] \
                and conv.messages[-1][1][-6:] == '</Img>':  # 检测图像标记结尾
            # 将问题追加到图像消息后面
            conv.messages[-1][1] = ' '.join([conv.messages[-1][1], text])
        else:
            # 创建新的用户消息
            conv.append_message(conv.roles[0], text)

    def answer_prepare(self, conv, img_list, max_new_tokens=300, num_beams=1, min_length=1, top_p=0.9,
                       repetition_penalty=1.05, length_penalty=1, temperature=1.0, max_length=2000, do_sample=False):
        """
        准备生成答案所需的embedding和生成参数。
        这是生成前的核心准备步骤。

        参数:
            conv: 对话状态对象
            img_list: 图像embedding列表（通常是encode_img后的结果）
            max_new_tokens: 最多生成的新token数
            num_beams: beam search的束宽
            min_length: 最小生成长度
            top_p: nucleus sampling参数
            repetition_penalty: 重复惩罚系数
            length_penalty: 长度惩罚系数
            temperature: 采样温度
            max_length: 最大总长度
            do_sample: 是否使用采样

        返回:
            generation_kwargs: 包含所有生成参数的字典
        """
        # 添加助手的空消息占位符（后续会填充生成的内容）
        conv.append_message(conv.roles[1], None)

        # 获取格式化的prompt字符串（包含系统指令、对话历史等）
        prompt = conv.get_prompt()

        # 将prompt和图像embedding融合为完整的输入embedding
        embs = self.model.get_context_emb(prompt, img_list)

        # 计算当前总长度，确保不超过模型最大长度
        current_max_len = embs.shape[1] + max_new_tokens
        if current_max_len - max_length > 0:
            print('Warning: The number of tokens in current conversation exceeds the max length. '
                  'The model will not see the contexts outside the range.')

        # 如果超过最大长度，进行截断（保留最后max_length个token）
        begin_idx = max(0, current_max_len - max_length)
        embs = embs[:, begin_idx:]  # 在序列维度上截断

        # 构建生成参数字典
        generation_kwargs = dict(
            inputs_embeds=embs,  # 输入embedding
            max_new_tokens=max_new_tokens,  # 最大生成token数
            stopping_criteria=self.stopping_criteria,  # 停止条件
            num_beams=num_beams,  # beam search束宽
            do_sample=do_sample,  # 是否采样
            min_length=min_length,  # 最小长度
            top_p=top_p,  # nucleus sampling
            repetition_penalty=repetition_penalty,  # 重复惩罚
            length_penalty=length_penalty,  # 长度惩罚
            temperature=float(temperature),  # 采样温度
        )
        return generation_kwargs

    def answer(self, conv, img_list, **kargs):
        """
        生成非流式答案（阻塞式）。

        参数:
            conv: 对话状态对象
            img_list: 图像embedding列表
            **kargs: 生成参数（传递给answer_prepare）

        返回:
            output_text: 生成的文本字符串
            output_token: 生成的token ID数组
        """
        # 准备生成参数
        generation_dict = self.answer_prepare(conv, img_list, **kargs)

        # 调用模型生成token
        output_token = self.model_generate(**generation_dict)[0]  # [seq_len]

        # 解码token为文本
        output_text = self.model.llama_tokenizer.decode(output_token, skip_special_tokens=True)

        # 后处理：移除停止标记和助手前缀
        output_text = output_text.split('###')[0]  # 移除停止标记 '###'
        output_text = output_text.split('Assistant:')[-1].strip()  # 提取助手回复部分

        # 将生成的答案填充到对话状态
        conv.messages[-1][1] = output_text

        # 返回文本和token（token用于后续分析）
        return output_text, output_token.cpu().numpy()

    def stream_answer(self, conv, img_list, **kargs):
        """
        生成流式答案（逐token返回）。
        适用于需要实时显示生成过程的场景。

        参数:
            conv: 对话状态对象
            img_list: 图像embedding列表
            **kargs: 生成参数

        返回:
            streamer: TextIteratorStreamer对象，可通过迭代获取生成的token
        """
        # 准备生成参数
        generation_kwargs = self.answer_prepare(conv, img_list, **kargs)

        # 创建流式生成器
        streamer = TextIteratorStreamer(self.model.llama_tokenizer, skip_special_tokens=True)
        generation_kwargs['streamer'] = streamer

        # 在新线程中启动生成（避免阻塞主线程）
        thread = Thread(target=self.model_generate, kwargs=generation_kwargs)
        thread.start()

        # 返回streamer，主程序可以通过迭代它来获取生成的文本
        return streamer

    def model_generate(self, *args, **kwargs):
        """
        包装模型生成方法，处理混合精度兼容性。

        参数:
            *args, **kwargs: 传递给model.llama_model.generate的参数
        """
        # 在自动混合精度上下文中调用生成（节省显存）
        with self.model.maybe_autocast():
            output = self.model.llama_model.generate(*args, **kwargs)
        return output

    def encode_img(self, img_list):
        """
        将图像编码为embedding并添加到img_list中。
        支持多种输入格式：路径、PIL Image、Tensor。

        参数:
            img_list: 列表，第一个元素是图像（将被替换为embedding）
                     后续元素是已编码的图像embedding
        """
        # 取出待编码的图像（从列表中弹出）
        image = img_list[0]
        img_list.pop(0)

        # 处理不同输入格式，统一转换为batch tensor
        if isinstance(image, str):  # 如果是图像路径
            raw_image = Image.open(image).convert('RGB')
            image = self.vis_processor(raw_image).unsqueeze(0).to(self.device)
        elif isinstance(image, Image.Image):  # 如果是PIL Image对象
            raw_image = image
            image = self.vis_processor(raw_image).unsqueeze(0).to(self.device)
        elif isinstance(image, torch.Tensor):  # 如果已是tensor
            if len(image.shape) == 3:  # 如果是[C, H, W]，添加batch维度
                image = image.unsqueeze(0)
            image = image.to(self.device)

        # 调用模型编码图像（通常使用CLIP等视觉编码器）
        image_emb, _ = self.model.encode_img(image)

        # 将编码后的embedding添加回列表（供后续使用）
        img_list.append(image_emb)

    def upload_img(self, image, conv, img_list):
        """
        上传图像到对话中。
        只是添加占位符，实际编码在encode_img中完成。

        参数:
            image: 图像数据（路径、PIL Image或tensor）
            conv: 对话状态对象
            img_list: 图像列表

        返回:
            msg: 确认消息
        """
        # 在对话中添加图像占位符（<Img><ImageHere></Img>）
        # 这是MiniGPT4的特定格式，告诉模型这里有一张图像
        conv.append_message(conv.roles[0], "<Img><ImageHere></Img>")

        # 将原始图像添加到img_list（后续encode_img会处理）
        img_list.append(image)

        return "Received."  # 返回确认消息