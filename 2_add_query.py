import json

def transform_data_robust(input_data):
    """
    更健壮的数据转换函数
    """
    transformed_data = []
    
    for item in input_data:
        # 创建新对象，复制所有原始字段
        new_item = item.copy()
        
        # 1. 添加raw_image字段（与images相同）
        new_item["raw_image"] = item.get("images", "")
        
        # 2. 提取query字段
        query = ""
        
        # 检查messages是否存在且非空
        messages = item.get("messages", [])
        if messages and isinstance(messages, list) and len(messages) > 0:
            # 尝试找到user角色的消息
            for message in messages:
                if message.get("role") == "user":
                    content = message.get("content", "")
                    if content:
                        # 查找"Text description: "
                        text_desc_prefix = "Text description:"
                        
                        # 方法1: 直接查找
                        start_idx = content.find(text_desc_prefix)
                        if start_idx != -1:
                            query = content[start_idx + len(text_desc_prefix):].strip()
                            break
                        
                        # 方法2: 如果没有找到，尝试按行分割查找
                        lines = content.split('\n')
                        for line in lines:
                            if line.strip().startswith(text_desc_prefix):
                                query = line.strip()[len(text_desc_prefix):].strip()
                                break
        
        new_item["query"] = query
        transformed_data.append(new_item)
    
    return transformed_data

# 使用方法
if __name__ == "__main__":
    # 从文件读取数据
    with open('input.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换数据
    result = transform_data_robust(data)
    
    # 保存结果
    with open('output.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    # 打印示例
    if result:
        print("第一个样本的转换结果：")
        print(f"raw_image: {result[0].get('raw_image')}")
        print(f"query: {result[0].get('query')}")
        print(f"\n共处理 {len(result)} 个样本")