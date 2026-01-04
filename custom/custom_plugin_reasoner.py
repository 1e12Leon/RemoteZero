import re
import numpy as np
from typing import List
from swift.plugin import ORM, orms
from scipy.optimize import linear_sum_assignment

class PolygonIoU(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        """
        分割任务奖励函数，直接计算模型输出的多边形与真实标注之间的IoU
        Args:
            completions (list[str]): 模型生成的输出文本列表
            solution (list[str]): 真实的边界框标注列表

        Returns:
            list[float]: IoU奖励值列表 (0.0 到 1.0)
        """
        rewards = []
        for content, sol in zip(completions, solution):
            try:
                # 从模型输出中提取<answer>标签内容
                match = re.search(r'<answer>(.*?)</answer>', content, re.DOTALL)
                if not match:
                    rewards.append(0.0)
                    continue
                
                # 解析模型输出和真实标注
                pred_str = match.group(1).strip()
                pred_polygons = self.extract_polygons_from_string(pred_str)
                gt_polygons = self.extract_polygons_from_string(sol)
                
                # 计算IoU奖励
                reward = self.calculate_polygon_iou(pred_polygons, gt_polygons)
                rewards.append(reward)
                
            except Exception as e:
                rewards.append(0.0)
        return rewards



    def extract_polygons_from_string(self, polygon_str: str) -> list:
        """
        直接从字符串中提取多边形坐标
        """
        # 处理空目标情况
        if polygon_str.strip() == "[]":
            return []
        
        # 提取所有数字序列
        all_numbers = re.findall(r'\d+\.?\d*', polygon_str)
        numbers = [float(num) for num in all_numbers]
        
        # 没有找到数字
        if not numbers:
            return []
        
        # 尝试分组为多边形
        polygons = []
        current_poly = []
        
        for num in numbers:
            current_poly.append(num)
            # 当当前多边形有至少6个值（3个点）且是偶数时，视为一个完整多边形
            if len(current_poly) >= 6 and len(current_poly) % 2 == 0:
                polygons.append(current_poly)
                current_poly = []
        
        # 处理最后一个多边形
        if len(current_poly) >= 6 and len(current_poly) % 2 == 0:
            polygons.append(current_poly)
        
        return polygons

    def calculate_polygon_iou(self, pred_polygons: list, gt_polygons: list) -> float:
        """
        计算两组多边形之间的IoU
        """
        # 处理空目标情况
        if not gt_polygons:
            return 1.0 if not pred_polygons else 0.0
        
        if not pred_polygons:
            return 0.0
        
        # 创建多边形对象
        gt_shapes = [self.create_polygon(poly) for poly in gt_polygons]
        pred_shapes = [self.create_polygon(poly) for poly in pred_polygons]
        
        # 过滤掉无效多边形
        gt_shapes = [shape for shape in gt_shapes if shape and self.is_valid_polygon(shape)]
        pred_shapes = [shape for shape in pred_shapes if shape and self.is_valid_polygon(shape)]
        
        if not gt_shapes:
            return 1.0 if not pred_shapes else 0.0
        
        # 计算每个真实多边形与预测多边形之间的IoU矩阵
        iou_matrix = np.zeros((len(gt_shapes), len(pred_shapes)))
        for i, gt_shape in enumerate(gt_shapes):
            for j, pred_shape in enumerate(pred_shapes):
                iou_matrix[i, j] = self.compute_polygon_iou(gt_shape, pred_shape)
        
        # 使用匈牙利算法找到最优匹配
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)  # 最大化IoU
        
        # 计算匹配对的IoU总和
        total_iou = 0.0
        matched_pairs = 0
        
        # 遍历所有匹配对
        for i, j in zip(row_ind, col_ind):
            iou = iou_matrix[i, j]
            if iou > 0:  # 只考虑正IoU的匹配
                total_iou += iou
                matched_pairs += 1
        
        # 对于未匹配的真实掩码，惩罚为0
        # 最终奖励 = (匹配对的IoU总和) / 真实掩码总数
        return total_iou / len(gt_shapes) if len(gt_shapes) > 0 else 0.0

    def create_polygon(self, coords: list) -> list:
        """从坐标列表创建多边形(点列表)"""
        try:
            # 将一维坐标列表转换为点数组
            points = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]
            return points
        except Exception:
            return None

    def is_valid_polygon(self, polygon: list) -> bool:
        """检查多边形是否有效(至少3个点)"""
        return len(polygon) >= 3

    def compute_polygon_iou(self, poly1: list, poly2: list) -> float:
        """计算两个多边形之间的IoU"""
        # 计算多边形面积
        area1 = self.polygon_area(poly1)
        area2 = self.polygon_area(poly2)
        
        # 计算交集面积
        intersection = self.polygon_intersection_area(poly1, poly2)
        
        # 计算并集面积
        union = area1 + area2 - intersection
        
        # 避免除零错误
        return intersection / union if union > 0 else 0.0

    def polygon_area(self, polygon: list) -> float:
        """计算多边形面积(使用鞋带公式)"""
        if len(polygon) < 3:
            return 0.0
        
        area = 0.0
        n = len(polygon)
        for i in range(n):
            x_i, y_i = polygon[i]
            x_j, y_j = polygon[(i+1)%n]
            area += (x_i * y_j) - (x_j * y_i)
        
        return abs(area) / 2.0

    def polygon_intersection_area(self, poly1: list, poly2: list) -> float:
        """计算两个多边形的相交面积(使用三角剖分近似法)"""
        # 简单实现：使用蒙特卡洛方法近似计算
        # 在实际应用中，可以使用更精确的算法如扫面线算法
        
        # 获取两多边形的边界框
        min_x = min(min(p[0] for p in poly1), min(p[0] for p in poly2))
        max_x = max(max(p[0] for p in poly1), max(p[0] for p in poly2))
        min_y = min(min(p[1] for p in poly1), min(p[1] for p in poly2))
        max_y = max(max(p[1] for p in poly1), max(p[1] for p in poly2))
        
        # 如果两个多边形不相交
        if (max_x - min_x) * (max_y - min_y) == 0:
            return 0.0
        
        # 采样点数(可根据精度需求调整)
        sample_points = 1000
        count = 0
        
        for _ in range(sample_points):
            # 在边界框内随机采样
            x = np.random.uniform(min_x, max_x)
            y = np.random.uniform(min_y, max_y)
            
            # 检查点是否在两个多边形内
            in_poly1 = self.point_in_polygon((x,y), poly1)
            in_poly2 = self.point_in_polygon((x,y), poly2)
            
            if in_poly1 and in_poly2:
                count += 1
        
        # 计算相交面积
        bbox_area = (max_x - min_x) * (max_y - min_y)
        return (count / sample_points) * bbox_area

    def point_in_polygon(self, point: tuple, polygon: list) -> bool:
        """判断点是否在多边形内(射线法)"""
        x, y = point
        n = len(polygon)
        inside = False
        
        px, py = polygon[0]
        for i in range(n+1):
            qx, qy = polygon[i % n]
            if y > min(py, qy):
                if y <= max(py, qy):
                    if x <= max(px, qx):
                        if py != qy:
                            xinters = (y-py)*(qx-px)/(qy-py)+px
                        if px == qx or x <= xinters:
                            inside = not inside
            px, py = qx, qy
        
        return inside
    
class BBoxIoU(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        """
        奖励函数，使用匈牙利匹配算法计算模型输出的边界框与真实边界框之间的最佳匹配IoU
        Args:
            completions (list[str]): 模型生成的输出文本列表
            solution (list[str]): 真实的边界框标注列表

        Returns:
            list[float]: IoU奖励值列表 (0.0 到 1.0)
        """
        rewards = []
        for content, sol in zip(completions, solution):
            try:
                # 从模型输出中提取<answer>标签内容
                match = re.search(r'<answer>(.*?)</answer>', content, re.DOTALL)
                if not match:
                    rewards.append(0.0)
                    continue
                
                # 解析模型输出和真实标注
                pred_str = match.group(1).strip()
                # print("pre:",pred_str)
                pred_boxes = self.parse_bbox(pred_str)
                gt_boxes = self.parse_bbox(sol)
                # print("pre:",pred_boxes)
                # print("gt:",gt_boxes)
                # 计算IoU奖励
                reward = self.calculate_iou_with_matching(pred_boxes, gt_boxes)
                rewards.append(reward)
                
            except Exception as e:
                rewards.append(0.0)
        return rewards

    def parse_bbox(self, bbox_str: str) -> list:
        """
        直接从字符串中提取边界框坐标
        支持格式: 
          - 单目标: [x1, y1, x2, y2] 
          - 多目标: [[x1,y1,x2,y2], [x1,y1,x2,y2], ...]
          - 空目标: []
        """
        # 处理空目标情况
        if bbox_str.strip() == "[]":
            return []
        
        # 提取所有数字序列
        bbox_matches = re.findall(r'\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]?', bbox_str)
        
        boxes = []
        for match in bbox_matches:
            try:
                # 转换为整数坐标
                coords = [int(x) for x in match]
                
                # 验证边界框有效性
                if len(coords) == 4 and coords[0] <= coords[2] and coords[1] <= coords[3]:
                    boxes.append(coords)
            except ValueError:
                continue
        
        return boxes

    def calculate_iou_with_matching(self, pred_boxes: list, gt_boxes: list) -> float:
        """
        使用匈牙利算法进行最优匹配后计算IoU
        """
        # 处理空目标情况
        if not gt_boxes:
            return 1.0 if not pred_boxes else 0.0
        
        if not pred_boxes:
            return 0.0
        
        # 计算边界框数量奖励
        count_penalty = self.calculate_count_penalty(len(pred_boxes), len(gt_boxes))

        # 创建IoU代价矩阵
        cost_matrix = np.zeros((len(gt_boxes), len(pred_boxes)))
        for i, gt in enumerate(gt_boxes):
            for j, pred in enumerate(pred_boxes):
                # 使用1-IoU作为代价（因为匈牙利算法最小化总代价）
                cost_matrix[i, j] = 1 - self.compute_single_iou(gt, pred)
        
        # 使用匈牙利算法找到最优匹配
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # 计算匹配对的IoU总和
        total_iou = 0.0
        matched_pairs = 0
        
        # 遍历所有匹配对
        for i, j in zip(row_ind, col_ind):
            iou = 1 - cost_matrix[i, j]  # 从代价转换回IoU
            if iou > 0:  # 只考虑正IoU的匹配
                total_iou += iou
                matched_pairs += 1
        
        # 对于未匹配的真实框，惩罚为0
        unmatched_gt = len(gt_boxes) - matched_pairs
        # 计算平均IoU
        avg_iou = total_iou / len(gt_boxes) if len(gt_boxes) > 0 else 0.0
        # if avg_iou >= 0.5:
        #     iou_rewards = 1
        # else:
        #     iou_rewards = 0
        # 最终奖励 = (匹配对的IoU总和) / 真实框总数
        return 0.7 * avg_iou + 0.3 * count_penalty
    @staticmethod
    def calculate_count_penalty(n_pred: int, n_gt: int) -> float:
        """
        计算边界框数量惩罚因子 (0.0 到 1.0)
        当预测数量与真实数量一致时为1.0，差异越大惩罚越重
        """
        # 处理零边界框情况
        if n_gt == 0:
            return 1.0 if n_pred == 0 else 0.0
        
        # 使用指数衰减函数计算惩罚因子
        diff_ratio = abs(n_pred - n_gt) / n_gt
        return np.exp(-2.0 * diff_ratio)  # 惩罚因子在[0,1]范围内
    
    @staticmethod
    def compute_single_iou(box1: list, box2: list) -> float:
        """
        计算两个边界框之间的IoU
        """
        # 确定交集坐标
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        # 计算交集面积
        inter_width = max(0, x2_inter - x1_inter)
        inter_height = max(0, y2_inter - y1_inter)
        inter_area = inter_width * inter_height
        
        # 计算各自面积
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        # 计算并集面积
        union_area = area1 + area2 - inter_area
        
        # 避免除零错误
        return inter_area / union_area if union_area > 0 else 0.0

# 注册指标
orms['external_refseg_acc'] = PolygonIoU
orms['external_vg_acc'] = BBoxIoU
