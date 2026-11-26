# coding=utf-8
"""单句 / 多句预测。

逻辑只有一份，在 main.py 的 Trainer.predict 里；这里只是把命令行参数转发过去，
避免又出现「predict.py 里另写一套特征编码，改了一处忘了另一处」的问题
（原来那一版没有传拼音/部首 id，只要模型用了这两路特征就直接崩）。

用法：
    python predict.py "景德镇手工制瓷技艺是国家级非物质文化遗产"
    python predict.py "句子A" "句子B"
    python predict.py --use_pinyin False "临时关掉拼音的消融预测"

默认读 checkpoints/<model_name>/model.pt（model_name 来自 variant.json），
换 checkpoint 用 --output_dir。
"""
import sys

from main import main as run_main


def main():
    # 把 predict.py 收到的参数原样接到 main.py 后面，并补上 --predict_text
    sys.argv = ['main.py', '--predict_text'] + sys.argv[1:]
    run_main()


if __name__ == '__main__':
    main()