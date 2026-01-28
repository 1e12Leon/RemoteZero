import json
import os

# 输入输出路径
input_json_file = "/home/leon.yao/deepdata/dataset/RemoteReason/RemoteZero/RemoteZero-data/RemoteZero_1k/test_1k.json"     # 替换为你自己的输入文件路径
output_json_file = "/home/leon.yao/deepdata/dataset/RemoteReason/RemoteZero/RemoteZero-data/RemoteZero_1k/test.json"   # 输出文件路径
new_folder_path = "/disk/deepdata/dataset/RemoteReason/RemoteZero/RemoteZero-data/RemoteZero_1k/images"  # 新的图像文件夹路径

# 读取原始 JSON 数据
with open(input_json_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 遍历列表中的每个元素
for item in data:
    image_path = item["images"]
    filename = os.path.basename(image_path)  # 获取文件名，例如 326590.png
    new_image_path = os.path.join(new_folder_path, filename)
    item["images"] = new_image_path
    item["raw_image"] = new_image_path


# 写入更新后的 JSON 数据
with open(output_json_file, 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2)

print("图像路径替换完成，结果已保存到:", output_json_file)