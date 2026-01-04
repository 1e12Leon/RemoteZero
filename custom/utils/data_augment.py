import numpy as np
import cv2
import re
import random
import copy
from PIL import Image, ImageEnhance

class Image_Augment():
    def __init__(self, config):
        self.version = config['version']
        self.task_type = config.get('task_type', None)
        self.do_flip_prob = config['do_flip_prob']
        self.do_rotation_prob = config['do_rotation_prob']
        self.do_translation_prob = config['do_translation_prob']
        self.do_scaling_prob = config['do_scaling_prob']
        self.do_randomcolor_prob = config['do_randomcolor_prob']
        self.degree = config['degree']
        self.scale = config['scale']
        self.h_bias = config['h_bias']
        self.w_bias = config['w_bias']
        self.saturation = config['saturation']
        self.brightness = config['brightness']
        self.contrast = config['contrast']
        self.sharpness = config['sharpness']
        self.start_token = config.get('start_token', None)
        self.end_token = config.get('end_token', None)

    def refine_points(self, points):
        for msg in points:
            for ps in msg:
                _ps = np.array(ps['ps'])
                valid = (_ps[:, 0] > 0) & (_ps[:, 0] < 1920) & (_ps[:, 1] > 0) & (_ps[:, 1] < 1080)
                for i in range(len(_ps)):
                    if valid[i] == False:
                        internal = None
                        for j in range(1, max(len(_ps)-i, i+1)):
                            if i+j < len(_ps):
                                if valid[i+j]:
                                    internal = _ps[i+j]
                                    break
                            if i-j > -1:
                                if valid[i-j]:
                                    internal = _ps[i-j]
                                    break
                        if internal is None:
                            _ps = np.array([])
                            break
                        n = 100
                        x1, y1 = _ps[i]
                        x2, y2 = internal
                        dx = (x2 - x1) / (n + 1)
                        dy = (y2 - y1) / (n + 1)
                        for k in range(1, n+1):
                            cur_point = np.array([x1 + k * dx, y1 + k * dy])
                            if (cur_point[0] > 0) & (cur_point[0] < 1920) & (cur_point[1] > 0) & (cur_point[1] < 1080):
                                _ps[i]  = cur_point
                                break
                ps['ps'] = _ps.tolist()
        return points


    def flip(self, images, points):
        images = [cv2.flip(img, 1) for img in images]
        H, W ,_ = images[-1].shape
        for msg in points:
            for ps in msg:
                _ps = np.array(ps['ps'])
                _ps[:, 0] = W - _ps[:, 0]
                ps['ps'] = _ps.tolist()
        return images, points

    def rotation(self, images, points):
        degree = np.random.uniform(self.degree[0], self.degree[1])
        H, W ,_ = images[-1].shape
        center = (W // 2, H // 2)
        M = cv2.getRotationMatrix2D(center, degree, 1.0)
        images = [cv2.warpAffine(img, M, (W, H)) for img in images]
        for msg in points:
            for ps in msg:
                _ps = np.ones((len(ps['ps']), 3))
                _ps[:, :2] = np.array(ps['ps'])
                _ps = M @ _ps.T
                ps['ps'] = _ps.T.tolist()
        return images, points

    def scaling(self, images, points):
        scale = np.random.uniform(self.scale[0], self.scale[1])
        H, W ,_ = images[-1].shape
        center = (W // 2, H // 2)
        M = cv2.getRotationMatrix2D(center, 0, scale)
        images = [cv2.warpAffine(img, M, (W, H)) for img in images]
        for msg in points:
            for ps in msg:
                _ps = np.ones((len(ps['ps']), 3))
                _ps[:, :2] = np.array(ps['ps'])
                _ps = M @ _ps.T
                ps['ps'] = _ps.T.tolist()
        return images, points


    def translation(self, images, points):
        h_bias = np.random.randint(self.h_bias[0], self.h_bias[1])
        w_bias = np.random.randint(self.w_bias[0], self.w_bias[1])
        H, W ,_ = images[-1].shape
        M = np.float32([[1, 0, w_bias], [0, 1, h_bias]])
        images = [cv2.warpAffine(img, M, (W, H)) for img in images]
        for msg in points:
            for ps in msg:
                _ps = np.ones((len(ps['ps']), 3))
                _ps[:, :2] = np.array(ps['ps'])
                _ps = M @ _ps.T
                ps['ps'] = _ps.T.tolist()
        return images, points

    def randomcolor(self, images):
        images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in images]
        if random.random() < self.saturation:
            random_factor = np.random.randint(8, 13) / 10.
            images = [ImageEnhance.Color(img).enhance(random_factor) for img in images]  # 饱和度
        if random.random() < self.brightness:
            random_factor = np.random.randint(8, 13) / 10.
            images = [ImageEnhance.Brightness(img).enhance(random_factor) for img in images]  # 亮度
        if random.random() < self.contrast:
            random_factor = np.random.randint(8, 13) / 10.
            images = [ImageEnhance.Contrast(img).enhance(random_factor) for img in images]  # 对比度
        if random.random() < self.sharpness:
            random_factor = np.random.randint(8, 13) / 10. 
            images = [ImageEnhance.Sharpness(img).enhance(random_factor) for img in images]  # 锐度
        return [cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR) for img in images]

    def do_augment(self, inputs):

        if len(inputs.images) == 0:
            return inputs
        
        points = []
        if self.start_token and self.end_token:
            pattern = fr'{re.escape(self.start_token)}.*?{re.escape(self.end_token)}'
            regex = re.compile(pattern, flags=re.DOTALL)
            for msg in inputs.messages:
                cur = []
                for match in regex.finditer(msg['content']):
                    start_pos = match.start()
                    end_pos = match.end()
                    matched_text = match.group()
                    if self.version == 'v2':
                        ps = matched_text.replace(self.start_token, '').replace(self.end_token, '').replace('(', '').replace(')','').split(',')
                        ps = list(map(float, ps))
                        ps = [(ps[i]*1.92, ps[i+1]*1.08) for i in range(len(ps)-1) if i%2==0]
                    elif self.version == 'v2_5':
                        raise NotImplementedError()
                    else:
                        raise NotImplementedError()
                    cur.append({'start_pos': start_pos, 'end_pos': end_pos, 'ps':ps})
                points.append(cur)
          
        images = [cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR) for img in inputs.images]

        if np.random.rand() < self.do_flip_prob:
            images, points = self.flip(images, points)
        if np.random.rand() < self.do_rotation_prob:
            images, points = self.rotation(images, points)
        if np.random.rand() < self.do_translation_prob:
            images, points = self.translation(images, points)
        if np.random.rand() < self.do_scaling_prob:
            images, points = self.scaling(images, points)
        if np.random.rand() < self.do_randomcolor_prob:
            images = self.randomcolor(images)

        # vis for debug
        # image = cv2.polylines(images[-1], [np.array(points[-1][-1]['ps'], dtype=np.int32)], isClosed=False, color=(0, 0, 255), thickness=8)
        # cv2.imwrite('/disk/deepdata/workspace/hh_work_dirs/test.png', image)

        if self.task_type == 'curbline':
            points = self.refine_points(points)
            images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in images]
            messages = copy.deepcopy(inputs.messages)
            W, H = (1920.0+1)/1000, (1080.0+1)/1000
            try:
                for i in range(len(points)):
                    for cur in points[i]:
                        messages[i]['content'] = messages[i]['content'][:cur['start_pos']] + self.start_token + "(%03d,%03d),(%03d,%03d),(%03d,%03d),(%03d,%03d)" \
                                                 %(round(cur['ps'][0][0]/W), round(cur['ps'][0][1]/H), round(cur['ps'][1][0]/W), round(cur['ps'][1][1]/H), \
                                                 round(cur['ps'][2][0]/W), round(cur['ps'][2][1]/H), round(cur['ps'][3][0]/W), round(cur['ps'][3][1]/H)) + self.end_token + messages[i]['content'][cur['end_pos']:]
                inputs.images = images
                inputs.messages = messages
            except:
                pass
            return inputs
        else:
            inputs.images = images
            return inputs
