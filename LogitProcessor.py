from transformers.generation import LogitsProcessor
from transformers import AutoTokenizer
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union
import math
import numpy as np
import torch

from transformers.utils import add_start_docstrings

LOGITS_PROCESSOR_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. [What are input IDs?](../glossary#input-ids)
        scores (`torch.FloatTensor` of shape `(batch_size, config.vocab_size)`):
            Prediction scores of a language modeling head. These can be logits for each vocabulary when not using beam
            search or log softmax for each vocabulary token when using beam search

    Return:
        `torch.FloatTensor` of shape `(batch_size, config.vocab_size)`: The processed prediction scores.

"""

class ConstrainedLogitsProcessor(LogitsProcessor):

    def __init__(
        self,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int,
        base_model: str = None
    ):
        # 1. 保存这个关键的“查字典”函数
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        # 2. 保存 Beam Search 的束宽（即每次生成几个候选）
        self._num_beams = num_beams
        # 3. 计数器，记录当前生成到了第几个 token
        self.count=0
        self.base_model = base_model
        # 4. 针对不同模型的 Prompt 格式处理
        if self.base_model.lower().find("gpt2") > -1:
            self.prefix_index = 4
        else:
            self.prefix_index = 3


    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # Step 1: 把预测分数转换为 Log Softmax 形式
        # 这样处理后，数值代表对数概率，范围通常是负数。
        scores = torch.nn.functional.log_softmax(scores, dim=-1)

        # Step 2: 创建一个全为 -1000000 的 Mask 矩阵
        # 这里的 -1000000 代表“负无穷大”。
        # 在概率论里，log(0) = -∞。所以把分数设为极小值，等于把概率设为 0。
        # 初始状态下，我们要把“所有 token”都禁掉，然后再把“合法 token”放开。
        mask = torch.full_like(scores, -1000000)

        # Step 3: 遍历每一个样本 (Batch) 和每一个候选束 (Beam)
        # input_ids 是当前所有生成的 token。view 操作是为了把扁平的 batch 拆回 (batch_size, num_beams)。
        for batch_id, beam_sent in enumerate(input_ids.view(-1, self._num_beams, input_ids.shape[-1])):
            for beam_id, sent in enumerate(beam_sent):
                # Step 4: 确定当前的“前缀” (Hash Key)
                # 我们需要把已经生成的内容拿出来，去问 prefix_allowed_tokens_fn：“下一步我可以走哪？”
                if self.count == 0:
                    # 如果是刚开始生成，取最后几个 token（对应 Prompt 的结尾）
                    hash_key = sent[-self.prefix_index:]
                else:
                    # 如果已经生成了一部分，取最新生成的那部分
                    hash_key=sent[-self.count:]
                hash_key = hash_key.tolist()
                # Step 5: 获取允许的 Token 列表
                # 这一步调用了外部传入的函数。
                # 比如目前生成了 "Apple iPh"，这个函数会返回 ["one", "ad"] 对应的 token ID。
                prefix_allowed_tokens = self._prefix_allowed_tokens_fn(batch_id, hash_key)

                if len(prefix_allowed_tokens) == 0:
                    continue
                    # Step 6: 解除封印（Unmasking）
                    # 在 Mask 矩阵中，把“允许的 token”的位置设为 0。
                    # 0 在 mask 中代表“不改变原始分数”。
                mask[batch_id * self._num_beams + beam_id, prefix_allowed_tokens] = 0
        # Step 7: 计数器加 1，表示这一步处理完了
        self.count += 1

        # Step 8: 施加 Mask
        # 原始分数 + Mask。
        # 如果是合法 token：原始分数 + 0 = 原始分数（保持不变）。
        # 如果是非法 token：原始分数 + (-1000000) = 极小的数（概率变为0）。
        scores = scores + mask
        return scores


class ItemTrieLogitsProcessor(LogitsProcessor):
    """Constrain each active row to a complete item-title token path.

    Unlike ``ConstrainedLogitsProcessor``, this implementation derives the
    generated prefix from each row itself.  It therefore does not depend on a
    global step counter or on reshaping rows by a separately supplied beam
    count.  If an active prefix is unknown, it forces EOS and records the
    event so the caller can audit it.
    """

    def __init__(self, prefix_map, prompt_length, prompt_prefix_length, eos_token_id):
        self.prefix_map = prefix_map
        self.prompt_length = int(prompt_length)
        self.prompt_prefix_length = int(prompt_prefix_length)
        self.eos_token_id = int(eos_token_id)
        self.invalid_prefix_events = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        constrained = torch.full_like(scores, -torch.inf)
        for row_index, row in enumerate(input_ids):
            generated = row[self.prompt_length:]
            if generated.numel() == 0:
                key = tuple(row[-self.prompt_prefix_length:].tolist())
            else:
                key = tuple(generated.tolist())

            allowed = self.prefix_map.get(key)
            if allowed:
                constrained[row_index, allowed] = scores[row_index, allowed]
                continue

            # Finished rows can be presented to a logits processor again by
            # batched generation.  Re-emitting EOS keeps them finished.  A
            # non-EOS miss is also terminated, but is retained for auditing.
            if not generated.numel() or generated[-1].item() != self.eos_token_id:
                self.invalid_prefix_events.append({
                    "row": row_index,
                    "generated_length": int(generated.numel()),
                    "prefix_ids": list(key),
                })
            constrained[row_index, self.eos_token_id] = scores[row_index, self.eos_token_id]
        return constrained
