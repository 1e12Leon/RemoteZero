from functools import partial
from typing import Any, Dict, List, Literal, Optional, Union
import torch

from swift.utils import get_env_args
from swift.llm.template.utils import Context, findall
from swift.llm.template.vision_utils import load_video_internvl, transform_image
from swift.llm.template.constant import MLLMTemplateType
from swift.llm.template.register import register_template
from swift.llm.template.template_inputs import InferRequest, StdTemplateInputs, TemplateInputs
from swift.llm.template.template.qwen import QwenTemplateMeta, Qwen2VLTemplate
from swift.llm.template.template.internvl import InternvlTemplate, Internvl2Template, _internvl2_system
from swift.llm.template.template.utils import ChatmlTemplateMeta

from utils.data_augment import Image_Augment

class Qwen2_5VLCustomTemplate(Qwen2VLTemplate):
    version = 'v2_5'
    norm_bbox = 'none'
    
    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        from qwen_vl_utils import fetch_image, fetch_video
        assert media_type in {'image', 'video'}
        # print(f"---------------------------------------------self.other_kwargs: {self.other_kwargs}")
        if media_type == 'image':
            image_input = {'image': inputs.images[index]}
            if "images_param" in self.other_kwargs:
                image_input.update(**self.other_kwargs["images_param"])
            inputs.images[index] = fetch_image(image_input)
            if self.mode == 'lmdeploy':
                return ['<|vision_start|>', [-100], '<|vision_end|>']
            else:
                return ['<|vision_start|><|image_pad|><|vision_end|>']
        else:
            video_input = {'video': inputs.videos[index]}
            if "videos_param" in self.other_kwargs:
                video_input.update(**self.other_kwargs["videos_param"])
            inputs.videos[index] = fetch_video(video_input).to(torch.uint8)
            return ['<|vision_start|><|video_pad|><|vision_end|>']
    
    @torch.inference_mode()
    def encode(self,
               inputs: Union[TemplateInputs, Dict[str, Any], InferRequest],
               return_template_inputs: bool = False) -> Dict[str, Any]:
        self.other_kwargs = {}
        if isinstance(inputs, Dict):
            self.other_kwargs = {key: value for key,value in inputs.items() 
                                 if key not in ["messages", "images", "audios", "videos"]}
        return super().encode(inputs, return_template_inputs)


register_template(
    QwenTemplateMeta(
        "qwen2_5_vl_custom",
        template_cls=Qwen2_5VLCustomTemplate))


class Internvl2CustomTemplate(Internvl2Template):
    
    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super(InternvlTemplate, self)._encode(inputs)
        input_ids = encoded['input_ids']
        idx_list = findall(input_ids, -100)
        labels = encoded['labels']
        images = inputs.images
        if images:
            has_video = bool(inputs.videos)
            input_size = get_env_args('input_size', int, 448)
            max_num = get_env_args('max_num', int, 12)
            video_max_num = get_env_args('video_max_num', int, 1)
            if has_video:
                max_num = video_max_num
            if "images_param" in self.other_kwargs:
                # target_width = self.other_kwargs["images_param"]["resized_width"]
                # target_height = self.other_kwargs["images_param"]["resized_height"]
                target_width = 960
                target_height = 540
                # resize the image
                images = [image.resize((target_width, target_height)) for image in images]
                # print(f"---------------------------------------------images: {len(images)}, {images[0].size}")
            pixel_values = [transform_image(image, input_size, max_num) for image in images]
            num_patches = [pv.shape[0] for pv in pixel_values]
            if self.model_info.torch_dtype == "float32":
                dtype = torch.float32
            elif self.model_info.torch_dtype == "bfloat16":
                dtype = torch.bfloat16
            elif self.model_info.torch_dtype == "float16":
                dtype = torch.float16
            else:
                dtype = self.model_info.torch_dtype
            pixel_values = torch.cat(pixel_values).to(dtype)
        else:
            pixel_values = None
            num_patches = []
        assert len(num_patches) == len(
            idx_list), f'len(num_patches): {len(num_patches)}, len(idx_list): {len(idx_list)}'

        def _get_new_tokens(i):
            img_tokens: List[int] = self.processor.encode(
                '<IMG_CONTEXT>', add_special_tokens=False) * self.num_image_token * num_patches[i]
            return img_tokens

        encoded['input_ids'], encoded['labels'] = self._extend_tokens(input_ids, labels, idx_list, _get_new_tokens)
        encoded['pixel_values'] = pixel_values
        return encoded

    @torch.inference_mode()
    def encode(self,
               inputs: Union[TemplateInputs, Dict[str, Any], InferRequest],
               return_template_inputs: bool = False) -> Dict[str, Any]:
        self.other_kwargs = {}
        if isinstance(inputs, Dict):
            self.other_kwargs = {key: value for key,value in inputs.items() 
                                 if key not in ["messages", "images", "audios", "videos"]}
        return super().encode(inputs, return_template_inputs)

    def compute_loss_context(self, model, inputs):
        if isinstance(model, ((
            torch.nn.parallel.DataParallel,
            torch.nn.parallel.DistributedDataParallel))):
            model = model.module    
        model_name = model.language_model.__class__.__name__.lower()
        if self._packing and 'internlm2' in model_name:
            position_ids = inputs['position_ids']
            modeling_module = model.language_model.model.layers[0].attention.__class__
            return self._patch_flash_attention_forward(modeling_module, position_ids, use_new_func=True)
        else:
            return super().compute_loss_context(model, inputs)
    
register_template(
    ChatmlTemplateMeta(
        "internvl2_5_custom",
        template_cls=Internvl2CustomTemplate,
        default_system=_internvl2_system))

# 沿边数据增强配置
config = {
    'version': 'v2',
    'task_type': 'curbline',
    'do_flip_prob': 0.1,
    'do_rotation_prob': 0.1,
    'do_translation_prob': 0.1,
    'do_scaling_prob': 0.1,
    'do_randomcolor_prob': 0.1,
    'degree': [-5, 5],
    'scale': [0.95, 1.05],
    'h_bias': [-10, 11],
    'w_bias': [-20, 21],
    'saturation': 0.5,
    'brightness': 1,
    'contrast': 0.5,
    'sharpness': 0.5,
    'start_token': '<|line_start|>',
    'end_token': '<|line_end|>',
}

class Qwen2VLCustomTemplate(Qwen2VLTemplate):
    augmentor = Image_Augment(config)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        from qwen_vl_utils import fetch_image, fetch_video
        assert media_type in {'image', 'video'}
        if media_type == 'image':
            # image resize
            resized_height = get_env_args('RESIZED_HEIGHT', int, 448)
            resized_width = get_env_args('RESIZED_WIDTH', int, 448)
            inputs.images[index] = fetch_image({'image': inputs.images[index], 'resized_height': resized_height, 'resized_width': resized_width})
            if self.mode == 'lmdeploy':
                return ['<|vision_start|>', [-100], '<|vision_end|>']
            else:
                return ['<|vision_start|><|image_pad|><|vision_end|>']
        else:
            inputs.videos[index] = fetch_video({'video': inputs.videos[index]}).to(torch.uint8)
            return ['<|vision_start|><|video_pad|><|vision_end|>']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        # data augment
        if get_env_args('DATA_AUGMENT', bool, False):
            inputs = self.augmentor.do_augment(inputs)
        return super()._encode(inputs)

    


register_template(
    QwenTemplateMeta(
        "qwen2_vl_custom",
        template_cls=Qwen2VLCustomTemplate))

