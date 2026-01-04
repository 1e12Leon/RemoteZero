import os
import re
import ast
import base64
import requests
import tempfile
import uuid
from io import BytesIO
from PIL import Image
from typing import List, Dict, Any, Optional
from swift.plugin import ORM, orms
import shutil

# ==================== 配置区域 ====================
# 验证服务地址（假设运行在GPU 0）
VERIFIER_URL = "http://127.0.0.1:8000/verify"

# ==================== 自验证奖励函数 ====================

class SelfVerifyReward(ORM):
    """
    自验证奖励函数 - 实现"生成-裁剪-自验证"闭环
    无需Ground Truth，通过模型自验证计算奖励
    """
    
    def __init__(self, verifier_url: str = VERIFIER_URL, timeout: int = 120, 
                 temp_dir: str = "/tmp/self_verify_images", area_penalty_weight: float = 0.5):
        """
        初始化自验证奖励函数
        
        Args:
            verifier_url: 验证服务地址
            timeout: 请求超时时间（秒）
            temp_dir: 临时图像存储目录
        """
        super().__init__()
        self.verifier_url = verifier_url
        self.timeout = timeout
        self.temp_dir = temp_dir
        self.area_penalty_weight = area_penalty_weight


        # 获取进程ID和GPU信息，用于唯一标识
        self.process_id = os.getpid()
        
        # 获取GPU信息（如果有）
        try:
            import torch
            self.gpu_id = torch.cuda.current_device() if torch.cuda.is_available() else -1
        except:
            self.gpu_id = -1
        
        # 创建临时目录
        self._create_temp_dir()
        
        # 创建HTTP会话
        self.session = requests.Session()
        self.session.timeout = timeout
        
        print(f"✅ 初始化SelfVerifyReward")
        print(f"   验证服务: {verifier_url}")
        print(f"   超时时间: {timeout}s")
        print(f"   临时目录: {temp_dir}")
        print(f"   进程ID: {self.process_id}, GPU ID: {self.gpu_id}")
    
    def _create_temp_dir(self):
        """创建临时目录"""
        # 为当前进程创建子目录
        self.process_temp_dir = os.path.join(
            self.temp_dir, 
            f"pid_{self.process_id}_gpu_{self.gpu_id}"
        )
        
        # 清理旧目录（如果有）
        if os.path.exists(self.process_temp_dir):
            try:
                shutil.rmtree(self.process_temp_dir)
            except:
                pass
        
        # 创建新目录
        os.makedirs(self.process_temp_dir, exist_ok=True)
        print(f"   创建临时目录: {self.process_temp_dir}")
    
    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        """
        计算自验证奖励
        
        Args:
            completions: 模型生成的输出文本列表（包含<think>和<answer>）
            solution: 真实标注（不使用，仅为了兼容接口）
            
        Returns:
            list[float]: 奖励值列表 (0.0 到 1.0)
        """
        # 从kwargs获取原始图像和查询
        raw_images = kwargs.get('raw_image', [])
        queries = kwargs.get('query', [])
        
        if not raw_images or not queries:
            print("⚠️ 警告: 未提供raw_images或queries参数")
            print(f"   raw_images长度: {len(raw_images) if raw_images else 0}")
            print(f"   queries长度: {len(queries) if queries else 0}")
            
            # 作为备选，尝试从batch_data获取
            batch_data = kwargs.get('batch_data', [])
            if batch_data:
                print("   尝试从batch_data中提取数据...")
                raw_images = []
                queries = []
                for item in batch_data:
                    if isinstance(item, dict):
                        # 尝试多种可能的字段名
                        img_path = item.get('image_path') or item.get('image') or item.get('img_path') or ''
                        query = item.get('query') or item.get('prompt') or item.get('text') or ''
                        if img_path and query:
                            raw_images.append(img_path)
                            queries.append(query)
                
                if not raw_images or not queries:
                    print("❌ 从batch_data中提取数据失败")
                    return [0.0] * len(completions)
            else:
                return [0.0] * len(completions)
        
        # 确保长度匹配
        min_len = min(len(completions), len(raw_images), len(queries))
        if min_len == 0:
            print("❌ 数据长度为0")
            return [0.0] * len(completions)
        
        print(f"✅ 开始计算奖励，处理{min_len}个样本...")
        
        rewards = []
        
        for i in range(min_len):
            try:
                completion = completions[i]
                image_path = raw_images[i]
                user_query = queries[i]
                
                # 打印基本信息
                print(f"📋 处理样本{i}:")
                print(f"   图像路径: {image_path}")
                print(f"   用户查询: {user_query[:50]}...")
                
                # 1. 验证图像文件存在
                if not os.path.exists(image_path):
                    print(f"❌ 图像文件不存在: {image_path}")
                    rewards.append(0.0)
                    continue
                
                # 获取图片尺寸用于计算比例
                try:
                    with Image.open(image_path) as tmp_img:
                        img_w, img_h = tmp_img.size
                        img_area = float(img_w * img_h)
                except:
                    rewards.append(0.0)
                    continue
                    
                # 2. 从模型输出中提取bbox
                bbox_list = self._extract_bbox(completion)
                print(f"   提取到 {len(bbox_list)} 个bbox")
                
                if not bbox_list:
                    # 未提取到有效bbox，奖励为0
                    print(f"   ❌ 未提取到有效bbox")
                    rewards.append(0.0)
                    continue
                
                # 3. 裁剪图片
                cropped_imgs = self._crop_image(image_path, bbox_list)
                if not cropped_imgs:
                    print(f"   ❌ 图片裁剪失败")
                    rewards.append(0.0)
                    continue
                
                # 4. 对每个bbox进行自验证，取最高奖励
                bbox_rewards = []
                for j, (cropped_img, bbox) in enumerate(zip(cropped_imgs, bbox_list)):
                    try:
                        # print(f"   验证bbox{j}: {bbox}")
                        # bbox_reward = self._verify_single_bbox(
                        #     cropped_img, 
                        #     user_query,
                        #     bbox,
                        #     sample_idx=i,
                        #     bbox_idx=j
                        # )
                        # bbox_rewards.append(bbox_reward)
                        # print(f"   bbox{j}奖励: {bbox_reward:.4f}")
                        # A. 获取验证分数 (0.0 或 1.0)
                        verify_score = self._verify_single_bbox(
                            cropped_img, user_query, bbox, sample_idx=i, bbox_idx=j
                        )
                        
                        # B. 计算面积惩罚
                        final_score = 0.0
                        if verify_score > 0.5: # 只有验证通过才计算惩罚，验证不通过直接0分
                            # 计算当前 bbox 面积
                            w = bbox[2] - bbox[0]
                            h = bbox[3] - bbox[1]
                            bbox_area = w * h
                            
                            # 计算占比
                            ratio = bbox_area / (img_area + 1e-6)
                            
                            # 施加惩罚
                            penalty = ratio * self.area_penalty_weight
                            final_score = verify_score - penalty
                            
                            # 保证不低于0
                            final_score = max(0.0, final_score)
                            
                            print(f"   [Debug] Verify:{verify_score} | Ratio:{ratio:.2f} | Penalty:-{penalty:.2f} | Final:{final_score:.2f}")
                        
                        bbox_rewards.append(final_score)
                    except Exception as e:
                        print(f"   ⚠️ bbox{j}验证失败: {e}")
                        bbox_rewards.append(0.0)
                
                # 5. 计算最终奖励
                if bbox_rewards:
                    # 取最高值，鼓励模型找到最好的区域
                    # final_reward = max(bbox_rewards)
                    final_reward = sum(bbox_rewards) / len(bbox_rewards)
                else:
                    final_reward = 0.0
                
                rewards.append(final_reward)
                print(f"   样本{i}最终奖励: {final_reward:.4f}")
                print("-" * 60)
                
            except Exception as e:
                print(f"❌ 样本{i}奖励计算异常: {e}")
                import traceback
                traceback.print_exc()
                rewards.append(0.0)
        
        # 如果长度不匹配，补充中性奖励
        if len(rewards) < len(completions):
            print(f"⚠️ 奖励数量({len(rewards)})少于补全数量({len(completions)})，补充中性奖励")
            rewards.extend([0.0] * (len(completions) - len(rewards)))
        
        return rewards
    
    def _extract_bbox(self, completion: str) -> List[List[int]]:
        """
        从模型输出中提取bbox坐标
        
        Args:
            completion: 模型生成的完整文本
            
        Returns:
            bbox列表，每个bbox为[x1, y1, x2, y2]
        """
        try:
            # 提取<answer>标签内容
            answer_match = re.search(r'<answer>(.*?)</answer>', completion, re.DOTALL)
            if not answer_match:
                # 如果没有<answer>标签，尝试直接解析整个内容
                answer_text = completion.strip()
            else:
                answer_text = answer_match.group(1).strip()
            
            # 处理空目标情况
            if not answer_text or answer_text == "[]":
                return []
            
            # 尝试直接解析为Python列表
            try:
                parsed = ast.literal_eval(answer_text)
                
                if isinstance(parsed, list):
                    if len(parsed) == 0:
                        return []
                    elif isinstance(parsed[0], (int, float)):
                        # 单bbox: [x1, y1, x2, y2]
                        if len(parsed) >= 4:
                            bbox = [int(float(coord)) for coord in parsed[:4]]
                            return [bbox]
                    elif isinstance(parsed[0], list):
                        # 多bbox: [[x1,y1,x2,y2], ...]
                        valid_bboxes = []
                        for bbox in parsed:
                            if isinstance(bbox, list) and len(bbox) >= 4:
                                try:
                                    bbox_int = [int(float(coord)) for coord in bbox[:4]]
                                    valid_bboxes.append(bbox_int)
                                except (ValueError, TypeError):
                                    continue
                        return valid_bboxes
            except (ValueError, SyntaxError, TypeError):
                # 如果解析失败，使用正则表达式提取
                pass
            
            # 使用正则表达式提取bbox
            bbox_pattern = r'\[([\d\.]+)\s*,\s*([\d\.]+)\s*,\s*([\d\.]+)\s*,\s*([\d\.]+)\]'
            matches = re.findall(bbox_pattern, answer_text)
            
            bboxes = []
            for match in matches:
                if len(match) == 4:
                    try:
                        bbox = [int(float(coord)) for coord in match]
                        bboxes.append(bbox)
                    except (ValueError, TypeError):
                        continue
            
            return bboxes
            
        except Exception as e:
            print(f"❌ bbox提取失败: {e}")
            return []
    
    def _crop_image(self, image_path: str, bbox_list: List[List[int]]) -> List[Image.Image]:
        """
        根据bbox列表裁剪图片
        
        Args:
            image_path: 原始图片路径
            bbox_list: bbox坐标列表
            
        Returns:
            裁剪后的图片列表
        """
        try:
            # 打开图片
            img = Image.open(image_path).convert("RGB")
            w, h = img.size
            
            cropped_images = []
            for bbox in bbox_list:
                if len(bbox) != 4:
                    continue
                
                # 确保坐标有效
                x1, y1, x2, y2 = bbox
                x1 = max(0, int(min(x1, x2)))
                y1 = max(0, int(min(y1, y2)))
                x2 = min(w, int(max(x1, x2)))
                y2 = min(h, int(max(y1, y2)))
                
                # 确保bbox有合理大小
                bbox_area = (x2 - x1) * (y2 - y1)
                min_area = 100  # 最小面积阈值
                max_area_ratio = 0.9  # 最大面积比例
                
                if (x2 > x1 + 5 and y2 > y1 + 5 and 
                    bbox_area >= min_area and 
                    bbox_area <= w * h * max_area_ratio):
                    cropped = img.crop((x1, y1, x2, y2))
                    cropped_images.append(cropped)
                else:
                    print(f"   ⚠️ 忽略无效bbox: {bbox}, 面积: {bbox_area}, 图像尺寸: {w}x{h}")
            
            return cropped_images
            
        except Exception as e:
            print(f"❌ 图片裁剪失败: {e}")
            return []
    
    def _save_temp_image(self, image: Image.Image, sample_idx: int, bbox_idx: int) -> str:
        """
        将图像保存到临时文件并返回文件路径
        
        Args:
            image: PIL图片对象
            sample_idx: 样本索引
            bbox_idx: bbox索引
            
        Returns:
            临时文件路径
        """
        try:
            # 生成唯一文件名
            timestamp = str(uuid.uuid4())[:8]
            filename = f"sample_{sample_idx}_bbox_{bbox_idx}_{timestamp}.jpg"
            filepath = os.path.join(self.process_temp_dir, filename)
            
            # 保存图像
            image.save(filepath, format="JPEG", quality=90)
            print(f"   保存临时图像: {filepath}")
            
            return filepath
            
        except Exception as e:
            print(f"❌ 保存临时图像失败: {e}")
            return ""
    
    def _create_verify_prompt(self, user_query: str) -> str:
        """
        创建验证用的prompt
        
        Args:
            user_query: 用户原始查询
            
        Returns:
            验证prompt文本
        """
        verify_prompt = (
            f"User Query: {user_query}\n\n"
            "Objective Verification: Does the provided image accurately show "
            "the object or scene described in the User Query above?\n\n"
            "Please analyze objectively and output your answer strictly as:\n"
            "<think>Your reasoning here</think>\n"
            "<answer>Yes</answer> or <answer>No</answer>"
        )
        
        return verify_prompt
    
    def _verify_single_bbox(self, cropped_img: Image.Image, 
                           user_query: str, 
                           bbox: List[int],
                           sample_idx: int = 0,
                           bbox_idx: int = 0) -> float:
        """
        验证单个bbox
        
        Args:
            cropped_img: 裁剪后的图片
            user_query: 用户原始查询
            bbox: bbox坐标
            sample_idx: 样本索引
            bbox_idx: bbox索引
            
        Returns:
            奖励分数 (0.0 到 1.0)
        """
        # 1. 保存临时图像
        temp_image_path = self._save_temp_image(cropped_img, sample_idx, bbox_idx)
        if not temp_image_path:
            return 0.0
        
        # 2. 构造验证请求
        verify_prompt = self._create_verify_prompt(user_query)
        
        # 构造请求，包含图像路径
        payload = {
            "messages": [{
                "role": "user",
                "content": verify_prompt
            }],
            "image_path": temp_image_path,  # 传递图像路径而不是Base64
            "completion": "",  # 添加这个字段以匹配服务端期望
            "temperature": 0.0
        }
        
        print(payload)

        # 3. 发送验证请求
        try:
            print(f"   发送验证请求到 {self.verifier_url}...")
            response = self.session.post(
                self.verifier_url,
                json=payload,
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"   验证服务响应状态: {response.status_code}")
                
                # 安全地获取字段
                verification_text = result.get('verification_reasoning', '') or result.get('verification_text', '')
                reward_score = float(result.get('reward', 0.0))
                
                # 解析奖励
                parsed_reward = self._parse_reward_from_response(verification_text, reward_score)
                
                return parsed_reward
            else:
                print(f"❌ 验证请求失败: {response.status_code}, 响应: {response.text}")
                return 0.0
                
        except requests.exceptions.Timeout:
            print(f"❌ 验证请求超时 (样本{sample_idx}-bbox{bbox_idx})")
            # 尝试删除临时文件
            try:
                os.remove(temp_image_path)
            except:
                pass
            return 0.0
        except requests.exceptions.ConnectionError:
            print("❌ 无法连接到验证服务")
            # 尝试删除临时文件
            try:
                os.remove(temp_image_path)
            except:
                pass
            return 0.0
        except Exception as e:
            print(f"❌ 验证过程异常: {e}")
            import traceback
            traceback.print_exc()
            # 尝试删除临时文件
            try:
                os.remove(temp_image_path)
            except:
                pass
            return 0.0
    
    def _parse_reward_from_response(self, verification_text: str, 
                                  api_reward: float) -> float:
        """
        从验证响应中解析奖励分数
        
        Args:
            verification_text: 验证模型的输出文本
            api_reward: API返回的奖励分数
            
        Returns:
            解析后的奖励分数
        """
        # 优先使用API返回的奖励分数
        if 0.0 <= api_reward <= 1.0 and api_reward != 0.0:
            print(f"   使用API奖励: {api_reward}")
            return api_reward
        
        # 如果API奖励无效，从文本中解析
        text_lower = verification_text.lower()
        print(f"   解析文本: {text_lower[:100]}...")
        
        # 提取<answer>标签
        answer_match = re.search(r'<answer>(.*?)</answer>', verification_text, re.DOTALL | re.IGNORECASE)
        if answer_match:
            answer_text = answer_match.group(1).strip().lower()
            print(f"   提取到answer: {answer_text}")
            if answer_text == "yes":
                return 1.0
            elif answer_text == "no":
                return 0.0
        
        # 如果没有<answer>标签，尝试直接匹配
        if 'yes' in text_lower and 'no' not in text_lower:
            return 1.0
        elif 'no' in text_lower and 'yes' not in text_lower:
            return 0.0
        
        # 更复杂的关键词匹配
        positive_keywords = [
            'yes', 'correct', 'accurate', 'matches', 'does show', 
            'good', 'valid', 'true', 'right', 'positive', 'affirmative'
        ]
        negative_keywords = [
            'no', 'incorrect', 'inaccurate', 'does not', "doesn't", 
            'not show', 'wrong', 'invalid', 'false', 'negative'
        ]
        
        # 统计关键词出现次数
        pos_count = sum(1 for word in positive_keywords if word in text_lower)
        neg_count = sum(1 for word in negative_keywords if word in text_lower)
        
        print(f"   正面关键词数: {pos_count}, 负面关键词数: {neg_count}")
        
        if pos_count > neg_count:
            return 0.8
        elif neg_count > pos_count:
            return 0.2
        else:
            return 0.0  # 中性奖励

# 注册奖励函数
orms['self_verify_reward'] = SelfVerifyReward
orms['external_self_verify'] = SelfVerifyReward
# orms['simple_self_verify'] = SelfVerifyReward""


# import os
# import re
# import ast
# import base64
# import requests
# import tempfile
# import uuid
# from io import BytesIO
# from PIL import Image
# from typing import List, Dict, Any, Optional
# from swift.plugin import ORM, orms
# import shutil

# # ==================== 配置区域 ====================
# # 验证服务地址（假设运行在GPU 0）
# VERIFIER_URL = "http://127.0.0.1:8000/verify"

# # ==================== 自验证奖励函数 ====================

# class SelfVerifyReward(ORM):
#     """
#     自验证奖励函数 - 实现"生成-裁剪-自验证"闭环
#     无需Ground Truth，通过模型自验证计算奖励
#     """
    
#     def __init__(self, verifier_url: str = VERIFIER_URL, timeout: int = 120, 
#                  temp_dir: str = "/tmp/self_verify_images"):
#         """
#         初始化自验证奖励函数
        
#         Args:
#             verifier_url: 验证服务地址
#             timeout: 请求超时时间（秒）
#             temp_dir: 临时图像存储目录
#         """
#         super().__init__()
#         self.verifier_url = verifier_url
#         self.timeout = timeout
#         self.temp_dir = temp_dir
        
#         # 获取进程ID和GPU信息，用于唯一标识
#         self.process_id = os.getpid()
        
#         # 获取GPU信息（如果有）
#         try:
#             import torch
#             self.gpu_id = torch.cuda.current_device() if torch.cuda.is_available() else -1
#         except:
#             self.gpu_id = -1
        
#         # 创建临时目录
#         self._create_temp_dir()
        
#         # 创建HTTP会话
#         self.session = requests.Session()
#         self.session.timeout = timeout
        
#         print(f"✅ 初始化SelfVerifyReward")
#         print(f"   验证服务: {verifier_url}")
#         print(f"   超时时间: {timeout}s")
#         print(f"   临时目录: {temp_dir}")
#         print(f"   进程ID: {self.process_id}, GPU ID: {self.gpu_id}")
    
#     def _create_temp_dir(self):
#         """创建临时目录"""
#         # 为当前进程创建子目录
#         self.process_temp_dir = os.path.join(
#             self.temp_dir, 
#             f"pid_{self.process_id}_gpu_{self.gpu_id}"
#         )
        
#         # 清理旧目录（如果有）
#         if os.path.exists(self.process_temp_dir):
#             try:
#                 shutil.rmtree(self.process_temp_dir)
#             except:
#                 pass
        
#         # 创建新目录
#         os.makedirs(self.process_temp_dir, exist_ok=True)
#         print(f"   创建临时目录: {self.process_temp_dir}")
    
#     def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
#         """
#         计算自验证奖励
        
#         Args:
#             completions: 模型生成的输出文本列表（包含<think>和<answer>）
#             solution: 真实标注（不使用，仅为了兼容接口）
            
#         Returns:
#             list[float]: 奖励值列表 (0.0 到 1.0)
#         """
#         # 从kwargs获取原始图像和查询
#         raw_images = kwargs.get('raw_image', [])
#         queries = kwargs.get('query', [])
        
#         if not raw_images or not queries:
#             print("⚠️ 警告: 未提供raw_images或queries参数")
#             print(f"   raw_images长度: {len(raw_images) if raw_images else 0}")
#             print(f"   queries长度: {len(queries) if queries else 0}")
            
#             # 作为备选，尝试从batch_data获取
#             batch_data = kwargs.get('batch_data', [])
#             if batch_data:
#                 print("   尝试从batch_data中提取数据...")
#                 raw_images = []
#                 queries = []
#                 for item in batch_data:
#                     if isinstance(item, dict):
#                         # 尝试多种可能的字段名
#                         img_path = item.get('image_path') or item.get('image') or item.get('img_path') or ''
#                         query = item.get('query') or item.get('prompt') or item.get('text') or ''
#                         if img_path and query:
#                             raw_images.append(img_path)
#                             queries.append(query)
                
#                 if not raw_images or not queries:
#                     print("❌ 从batch_data中提取数据失败")
#                     return [0.0] * len(completions)
#             else:
#                 return [0.0] * len(completions)
        
#         # 确保长度匹配
#         min_len = min(len(completions), len(raw_images), len(queries))
#         if min_len == 0:
#             print("❌ 数据长度为0")
#             return [0.0] * len(completions)
        
#         print(f"✅ 开始计算奖励，处理{min_len}个样本...")
        
#         rewards = []
        
#         for i in range(min_len):
#             try:
#                 completion = completions[i]
#                 image_path = raw_images[i]
#                 user_query = queries[i]
                
#                 # 打印基本信息
#                 print(f"📋 处理样本{i}:")
#                 print(f"   图像路径: {image_path}")
#                 print(f"   用户查询: {user_query[:50]}...")
                
#                 # 1. 验证图像文件存在
#                 if not os.path.exists(image_path):
#                     print(f"❌ 图像文件不存在: {image_path}")
#                     rewards.append(0.0)
#                     continue
                
#                 # 2. 从模型输出中提取bbox
#                 bbox_list = self._extract_bbox(completion)
#                 print(f"   提取到 {len(bbox_list)} 个bbox")
                
#                 if not bbox_list:
#                     # 未提取到有效bbox，奖励为0
#                     print(f"   ❌ 未提取到有效bbox")
#                     rewards.append(0.0)
#                     continue
                
#                 # 3. 裁剪图片
#                 cropped_imgs = self._crop_image(image_path, bbox_list)
#                 if not cropped_imgs:
#                     print(f"   ❌ 图片裁剪失败")
#                     rewards.append(0.0)
#                     continue
                
#                 # 4. 对每个bbox进行自验证，取最高奖励
#                 bbox_rewards = []
#                 for j, (cropped_img, bbox) in enumerate(zip(cropped_imgs, bbox_list)):
#                     try:
#                         print(f"   验证bbox{j}: {bbox}")
#                         bbox_reward = self._verify_single_bbox(
#                             cropped_img, 
#                             user_query,
#                             bbox,
#                             sample_idx=i,
#                             bbox_idx=j
#                         )
#                         bbox_rewards.append(bbox_reward)
#                         print(f"   bbox{j}奖励: {bbox_reward:.4f}")
#                     except Exception as e:
#                         print(f"   ⚠️ bbox{j}验证失败: {e}")
#                         bbox_rewards.append(0.0)
                
#                 # 5. 计算最终奖励
#                 if bbox_rewards:
#                     # 取最高值，鼓励模型找到最好的区域
#                     # final_reward = max(bbox_rewards)
#                     final_reward = sum(bbox_rewards) / len(bbox_rewards)
#                 else:
#                     final_reward = 0.0
                
#                 rewards.append(final_reward)
#                 print(f"   样本{i}最终奖励: {final_reward:.4f}")
#                 print("-" * 60)
                
#             except Exception as e:
#                 print(f"❌ 样本{i}奖励计算异常: {e}")
#                 import traceback
#                 traceback.print_exc()
#                 rewards.append(0.0)
        
#         # 如果长度不匹配，补充中性奖励
#         if len(rewards) < len(completions):
#             print(f"⚠️ 奖励数量({len(rewards)})少于补全数量({len(completions)})，补充中性奖励")
#             rewards.extend([0.0] * (len(completions) - len(rewards)))
        
#         return rewards
    
#     def _extract_bbox(self, completion: str) -> List[List[int]]:
#         """
#         从模型输出中提取bbox坐标
        
#         Args:
#             completion: 模型生成的完整文本
            
#         Returns:
#             bbox列表，每个bbox为[x1, y1, x2, y2]
#         """
#         try:
#             # 提取<answer>标签内容
#             answer_match = re.search(r'<answer>(.*?)</answer>', completion, re.DOTALL)
#             if not answer_match:
#                 # 如果没有<answer>标签，尝试直接解析整个内容
#                 answer_text = completion.strip()
#             else:
#                 answer_text = answer_match.group(1).strip()
            
#             # 处理空目标情况
#             if not answer_text or answer_text == "[]":
#                 return []
            
#             # 尝试直接解析为Python列表
#             try:
#                 parsed = ast.literal_eval(answer_text)
                
#                 if isinstance(parsed, list):
#                     if len(parsed) == 0:
#                         return []
#                     elif isinstance(parsed[0], (int, float)):
#                         # 单bbox: [x1, y1, x2, y2]
#                         if len(parsed) >= 4:
#                             bbox = [int(float(coord)) for coord in parsed[:4]]
#                             return [bbox]
#                     elif isinstance(parsed[0], list):
#                         # 多bbox: [[x1,y1,x2,y2], ...]
#                         valid_bboxes = []
#                         for bbox in parsed:
#                             if isinstance(bbox, list) and len(bbox) >= 4:
#                                 try:
#                                     bbox_int = [int(float(coord)) for coord in bbox[:4]]
#                                     valid_bboxes.append(bbox_int)
#                                 except (ValueError, TypeError):
#                                     continue
#                         return valid_bboxes
#             except (ValueError, SyntaxError, TypeError):
#                 # 如果解析失败，使用正则表达式提取
#                 pass
            
#             # 使用正则表达式提取bbox
#             bbox_pattern = r'\[([\d\.]+)\s*,\s*([\d\.]+)\s*,\s*([\d\.]+)\s*,\s*([\d\.]+)\]'
#             matches = re.findall(bbox_pattern, answer_text)
            
#             bboxes = []
#             for match in matches:
#                 if len(match) == 4:
#                     try:
#                         bbox = [int(float(coord)) for coord in match]
#                         bboxes.append(bbox)
#                     except (ValueError, TypeError):
#                         continue
            
#             return bboxes
            
#         except Exception as e:
#             print(f"❌ bbox提取失败: {e}")
#             return []
    
#     def _crop_image(self, image_path: str, bbox_list: List[List[int]]) -> List[Image.Image]:
#         """
#         根据bbox列表裁剪图片
        
#         Args:
#             image_path: 原始图片路径
#             bbox_list: bbox坐标列表
            
#         Returns:
#             裁剪后的图片列表
#         """
#         try:
#             # 打开图片
#             img = Image.open(image_path).convert("RGB")
#             w, h = img.size
            
#             cropped_images = []
#             for bbox in bbox_list:
#                 if len(bbox) != 4:
#                     continue
                
#                 # 确保坐标有效
#                 x1, y1, x2, y2 = bbox
#                 x1 = max(0, int(min(x1, x2)))
#                 y1 = max(0, int(min(y1, y2)))
#                 x2 = min(w, int(max(x1, x2)))
#                 y2 = min(h, int(max(y1, y2)))
                
#                 # 确保bbox有合理大小
#                 bbox_area = (x2 - x1) * (y2 - y1)
#                 min_area = 100  # 最小面积阈值
#                 max_area_ratio = 0.9  # 最大面积比例
                
#                 if (x2 > x1 + 5 and y2 > y1 + 5 and 
#                     bbox_area >= min_area and 
#                     bbox_area <= w * h * max_area_ratio):
#                     cropped = img.crop((x1, y1, x2, y2))
#                     cropped_images.append(cropped)
#                 else:
#                     print(f"   ⚠️ 忽略无效bbox: {bbox}, 面积: {bbox_area}, 图像尺寸: {w}x{h}")
            
#             return cropped_images
            
#         except Exception as e:
#             print(f"❌ 图片裁剪失败: {e}")
#             return []
    
#     def _save_temp_image(self, image: Image.Image, sample_idx: int, bbox_idx: int) -> str:
#         """
#         将图像保存到临时文件并返回文件路径
        
#         Args:
#             image: PIL图片对象
#             sample_idx: 样本索引
#             bbox_idx: bbox索引
            
#         Returns:
#             临时文件路径
#         """
#         try:
#             # 生成唯一文件名
#             timestamp = str(uuid.uuid4())[:8]
#             filename = f"sample_{sample_idx}_bbox_{bbox_idx}_{timestamp}.jpg"
#             filepath = os.path.join(self.process_temp_dir, filename)
            
#             # 保存图像
#             image.save(filepath, format="JPEG", quality=90)
#             print(f"   保存临时图像: {filepath}")
            
#             return filepath
            
#         except Exception as e:
#             print(f"❌ 保存临时图像失败: {e}")
#             return ""
    
#     def _create_verify_prompt(self, user_query: str) -> str:
#         """
#         创建验证用的prompt
        
#         Args:
#             user_query: 用户原始查询
            
#         Returns:
#             验证prompt文本
#         """
#         verify_prompt = (
#             f"User Query: {user_query}\n\n"
#             "Objective Verification: Does the provided image accurately show "
#             "the object or scene described in the User Query above?\n\n"
#             "Please analyze objectively and output your answer strictly as:\n"
#             "<think>Your reasoning here</think>\n"
#             "<answer>Yes</answer> or <answer>No</answer>"
#         )
        
#         return verify_prompt
    
#     def _verify_single_bbox(self, cropped_img: Image.Image, 
#                            user_query: str, 
#                            bbox: List[int],
#                            sample_idx: int = 0,
#                            bbox_idx: int = 0) -> float:
#         """
#         验证单个bbox
        
#         Args:
#             cropped_img: 裁剪后的图片
#             user_query: 用户原始查询
#             bbox: bbox坐标
#             sample_idx: 样本索引
#             bbox_idx: bbox索引
            
#         Returns:
#             奖励分数 (0.0 到 1.0)
#         """
#         # 1. 保存临时图像
#         temp_image_path = self._save_temp_image(cropped_img, sample_idx, bbox_idx)
#         if not temp_image_path:
#             return 0.0
        
#         # 2. 构造验证请求
#         verify_prompt = self._create_verify_prompt(user_query)
        
#         # 构造请求，包含图像路径
#         payload = {
#             "messages": [{
#                 "role": "user",
#                 "content": verify_prompt
#             }],
#             "image_path": temp_image_path,  # 传递图像路径而不是Base64
#             "completion": "",  # 添加这个字段以匹配服务端期望
#             "temperature": 0.0
#         }
        
#         print(payload)

#         # 3. 发送验证请求
#         try:
#             print(f"   发送验证请求到 {self.verifier_url}...")
#             response = self.session.post(
#                 self.verifier_url,
#                 json=payload,
#                 timeout=self.timeout
#             )
            
#             if response.status_code == 200:
#                 result = response.json()
#                 print(f"   验证服务响应状态: {response.status_code}")
                
#                 # 安全地获取字段
#                 verification_text = result.get('verification_reasoning', '') or result.get('verification_text', '')
#                 reward_score = float(result.get('reward', 0.0))
                
#                 # 解析奖励
#                 parsed_reward = self._parse_reward_from_response(verification_text, reward_score)
                
#                 return parsed_reward
#             else:
#                 print(f"❌ 验证请求失败: {response.status_code}, 响应: {response.text}")
#                 return 0.0
                
#         except requests.exceptions.Timeout:
#             print(f"❌ 验证请求超时 (样本{sample_idx}-bbox{bbox_idx})")
#             # 尝试删除临时文件
#             try:
#                 os.remove(temp_image_path)
#             except:
#                 pass
#             return 0.0
#         except requests.exceptions.ConnectionError:
#             print("❌ 无法连接到验证服务")
#             # 尝试删除临时文件
#             try:
#                 os.remove(temp_image_path)
#             except:
#                 pass
#             return 0.0
#         except Exception as e:
#             print(f"❌ 验证过程异常: {e}")
#             import traceback
#             traceback.print_exc()
#             # 尝试删除临时文件
#             try:
#                 os.remove(temp_image_path)
#             except:
#                 pass
#             return 0.0
    
#     def _parse_reward_from_response(self, verification_text: str, 
#                                   api_reward: float) -> float:
#         """
#         从验证响应中解析奖励分数
        
#         Args:
#             verification_text: 验证模型的输出文本
#             api_reward: API返回的奖励分数
            
#         Returns:
#             解析后的奖励分数
#         """
#         # 优先使用API返回的奖励分数
#         if 0.0 <= api_reward <= 1.0 and api_reward != 0.0:
#             print(f"   使用API奖励: {api_reward}")
#             return api_reward
        
#         # 如果API奖励无效，从文本中解析
#         text_lower = verification_text.lower()
#         print(f"   解析文本: {text_lower[:100]}...")
        
#         # 提取<answer>标签
#         answer_match = re.search(r'<answer>(.*?)</answer>', verification_text, re.DOTALL | re.IGNORECASE)
#         if answer_match:
#             answer_text = answer_match.group(1).strip().lower()
#             print(f"   提取到answer: {answer_text}")
#             if answer_text == "yes":
#                 return 1.0
#             elif answer_text == "no":
#                 return 0.0
        
#         # 如果没有<answer>标签，尝试直接匹配
#         if 'yes' in text_lower and 'no' not in text_lower:
#             return 1.0
#         elif 'no' in text_lower and 'yes' not in text_lower:
#             return 0.0
        
#         # 更复杂的关键词匹配
#         positive_keywords = [
#             'yes', 'correct', 'accurate', 'matches', 'does show', 
#             'good', 'valid', 'true', 'right', 'positive', 'affirmative'
#         ]
#         negative_keywords = [
#             'no', 'incorrect', 'inaccurate', 'does not', "doesn't", 
#             'not show', 'wrong', 'invalid', 'false', 'negative'
#         ]
        
#         # 统计关键词出现次数
#         pos_count = sum(1 for word in positive_keywords if word in text_lower)
#         neg_count = sum(1 for word in negative_keywords if word in text_lower)
        
#         print(f"   正面关键词数: {pos_count}, 负面关键词数: {neg_count}")
        
#         if pos_count > neg_count:
#             return 0.8
#         elif neg_count > pos_count:
#             return 0.2
#         else:
#             return 0.0  # 中性奖励

# # 注册奖励函数
# orms['self_verify_reward'] = SelfVerifyReward
# orms['external_self_verify'] = SelfVerifyReward
# # orms['simple_self_verify'] = SelfVerifyReward