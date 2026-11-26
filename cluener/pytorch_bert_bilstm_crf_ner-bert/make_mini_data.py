import pickle
import os
from preprocess_ich import BertFeature  # 加上这一行

data_path = './data/ich_ner/final_data'

def make_mini(pkl_name, mini_size):
    with open(os.path.join(data_path, pkl_name + '.pkl'), 'rb') as f:
        features, callback_info = pickle.load(f)
    mini_features = features[:mini_size]
    mini_callback = callback_info[:mini_size]
    mini_name = 'mini_' + pkl_name
    with open(os.path.join(data_path, mini_name + '.pkl'), 'wb') as f:
        pickle.dump((features[:mini_size], callback_info[:mini_size]), f)
    print(f"已生成 {mini_name}.pkl，包含 {len(mini_features)} 条数据")

make_mini('train', 200)
make_mini('dev', 50)