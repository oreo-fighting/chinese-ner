import pickle
import os
# 必须加这一行，否则 pickle 解包时会找不到 BertFeature 类
from preprocess import BertFeature


def inspect_pkl(file_path, name):
    print(f"\n{'=' * 20} 正在检查 {name} {'=' * 20}")
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return

    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    # 1. 看看解包出来是几个元素
    print(f"文件解包后的元素个数: {len(data)} (应该是2个：features 和 callback_info)")

    features = data[0]
    callback_info = data[1]

    print(f"总样本数: {len(features)}")

    # 2. 检查 Feature 里面到底存了什么属性
    first_feature = features[0]
    print(f"\n--- [1] Feature 对象的属性 ---")
    print(f"对象类型: {type(first_feature)}")
    print(f"包含的属性: {vars(first_feature).keys()}")
    print(f"token_ids 长度: {len(first_feature.token_ids)}")

    # 3. 检查 callback_info 的格式
    first_callback = callback_info[0]
    print(f"\n--- [2] Callback Info 对象的属性 ---")
    print(f"文本 (第一句): {first_callback[0]}")
    gt_entities = first_callback[1]
    print(f"实体字典类型: {type(gt_entities)}")
    print(f"实体字典的键: {list(gt_entities.keys())}")

    # ==================== 核心新增：找一个有实体的句子 ====================
    print(f"\n--- [3] 寻找包含实体的句子 (看标签是否转为数字) ---")
    found = False
    for i in range(len(features)):
        # 如果这个句子的 labels 里有大于 0 的数字（说明有实体）
        if any(label > 0 for label in features[i].labels):
            print(f"✅ 找到包含实体的句子 (第 {i} 句):")
            print(f"文本: {callback_info[i][0]}")
            print(f"真实标签数字 (labels): {features[i].labels[:30]}")
            print(f"真实实体字典: {callback_info[i][1]}")
            found = True
            break

    if not found:
        print("❌ 警告：前1000句中未找到任何实体！这说明你的预处理可能全标成了0！")


# 替换成你本地真实的绝对路径或相对路径
ich_path = "./data/ich_ner/final_data/train.pkl"
weibo_path = "./data/weibo/final_data/train.pkl"

inspect_pkl(ich_path, "ICH (非遗)")
inspect_pkl(weibo_path, "Weibo (微博)")