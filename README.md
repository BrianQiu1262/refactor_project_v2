# Refactored EMG / NMF Training Project



## 目录
- `lvmodel/layers`: 公共基础层
- `lvmodel/backbones`: 可独立训练的时序 backbone
- `lvmodel/fusion`: 任务级融合模型
- `data`: 数据处理、滑窗、NMF、切分
- `engine`: trainer 与指标
- `scripts`: 训练入口


## 运行
```bash
python -m scripts.train --config configs/default.yaml
```
