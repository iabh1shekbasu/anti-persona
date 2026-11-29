"""Backbone classes by VLM type, imported on first use.

Upstream MyVLM imports the BLIP-2, LLaVA and MiniGPT-v2 classes at module level, so even the LLaVA path needs the
packages of the other two (decord, webdataset, iopath, timm, ...). These two functions import only the selected
backbone. Added for the Anti-Persona release; behaviour is otherwise unchanged.
"""
from myvlm.common import VLMType


def wrapper_class(vlm_type):
    if vlm_type == VLMType.LLAVA:
        from vlms.llava_wrapper import LLaVAWrapper
        return LLaVAWrapper
    if vlm_type == VLMType.BLIP2:
        from vlms.blip2_wrapper import BLIP2Wrapper
        return BLIP2Wrapper
    if vlm_type == VLMType.MINIGPT_V2:
        from vlms.minigpt_wrapper import MiniGPTWrapper
        return MiniGPTWrapper
    raise ValueError(f'unknown VLM type: {vlm_type}')


def myvlm_class(vlm_type):
    if vlm_type == VLMType.LLAVA:
        from myvlm.myllava import MyLLaVA
        return MyLLaVA
    if vlm_type == VLMType.BLIP2:
        from myvlm.myblip2 import MyBLIP2
        return MyBLIP2
    if vlm_type == VLMType.MINIGPT_V2:
        from myvlm.myminigpt_v2 import MyMiniGPT_v2
        return MyMiniGPT_v2
    raise ValueError(f'unknown VLM type: {vlm_type}')
