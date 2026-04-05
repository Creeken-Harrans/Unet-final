# Unet-final 项目重构说明

## 1. 项目目标

这个项目的目标是完成一个单通道输入、单通道输出的二值分割任务。  
训练数据位于：

```text
Deep-Learning-master/Deep-Learning-master/Pytorch-Seg/lesson-2/data/train
```

测试数据位于：

```text
Deep-Learning-master/Deep-Learning-master/Pytorch-Seg/lesson-2/data/test
```

当前项目已经不再使用手写 U-Net 结构，而是直接使用：

```python
dynamic_network_architectures.architectures.unet.PlainConvUNet
```

本 README 不是简单介绍文件用途，而是完整总结这次重构过程中每一步发现了什么问题、改了哪里、为什么这样改。

---

## 2. 重构前的核心问题

在开始重构前，项目存在以下几个明显问题。

### 2.1 网络结构是手写的

原项目把 U-Net 拆成了手写模块，例如：

- `DoubleConv`
- `Down`
- `Up`
- `OutConv`

这些模块原本定义在 `unet_parts.py`，然后由 `unet_model.py` 组装成一个标准 U-Net。

问题在于：

- 这和当前要求不符。当前要求是不要手动定义 U-Net 结构。
- 手写结构维护成本更高，后续改 backbone、改层数、改通道数都需要重新改实现。
- 一旦后面需要做轻量化或统一接口，手写结构会拖慢调整速度。

### 2.2 训练脚本最开始的思路容易导致过拟合误判

原始训练思路里容易出现一个典型问题：  
如果只盯训练损失，模型会越来越“会记住训练集”，但泛化能力不一定变好。

对于这个项目尤其明显，因为：

- 总样本数很少，只有 30 张训练图。
- 如果按 `train_ratio=0.7` 划分，真正用于训练的只有约 21 张。
- 数据量这么小，模型很容易过拟合。

因此，模型选择必须以验证集为准，而不是只看训练集。

### 2.3 当前数据规模和原始模型容量不匹配

原模型通道数偏大，等价于一个较重的 U-Net。

这会带来两个问题：

- 训练集很少时，参数量偏大，更容易过拟合。
- 权重文件体积很大，也说明模型容量相对当前任务偏重。

### 2.4 `BatchNorm2d` 与 `batch_size=1` 的组合不理想

这个项目默认就是：

```python
batch_size=1
```

在这种情况下使用 `BatchNorm2d` 通常不稳，因为 batch 统计量噪声太大。  
这类小样本、小 batch 分割任务里，`BatchNorm2d` 往往不是理想选择。

### 2.5 输入数据没有统一归一化

原先输入灰度图是 `0~255` 的整数值直接送进网络。  
这会导致：

- 训练和优化器对学习率更敏感。
- 不同图像亮度差异更难处理。
- 训练和推理如果处理不一致，效果会漂移。

### 2.6 数据增强过弱

最初的数据增强几乎只有简单翻转。  
对只有几十张图的小数据集来说，这样的增强不够。

### 2.7 学习率策略不够规范

之前做过一种“验证集不下降再降学习率”的方案，也就是触发式下降。  
这个方案不是错，但它不是严格意义上的“逐步降低学习率”。

如果你希望学习率随着训练过程平滑地、规范地下降，那么更标准的做法应该是：

- warmup
- 然后 cosine decay 或其他显式 epoch-based 衰减

---

## 3. 这次重构的完整过程

下面按步骤说明这次到底改了什么。

### 第一步：移除手写 U-Net，直接改为 `PlainConvUNet`

#### 发现的问题

原项目自己定义了 U-Net 编码器和解码器模块，不符合“不要手动定义 U-Net 结构”的要求。

#### 修改了哪里

- `unet_parts.py`
- `unet_model.py`
- `predict.py`
- `train_with_val.py`

#### 怎么改的

- 删除了手写的 `unet_parts.py`。
- 将 `unet_model.py` 改写为直接基于 `PlainConvUNet` 构建模型。
- 增加 `build_model(n_channels=1, n_classes=1)` 作为统一模型构造入口。
- 训练和推理脚本不再依赖旧的手写模块，而是统一调用 `build_model(...)`。

#### 为什么这样改

- 满足“直接使用 `PlainConvUNet`”的要求。
- 把架构定义交给成熟库实现，减少手写结构错误。
- 后续如果要缩小模型、换 norm、改 stage 配置，只需要改一处。

#### 结果

当前模型定义位于：

- [unet_model.py](/home/Creeken/Desktop/machine-learning-test/Unet-final/unet_model.py)

已经不再手写 U-Net 主体结构。

---

### 第二步：解决 `PlainConvUNet` 对输入尺寸的约束

#### 发现的问题

`PlainConvUNet` 在多次下采样和上采样时，对输入尺寸更敏感。  
如果输入尺寸不是合适的倍数，跳跃连接时可能出现空间尺寸对不齐。

这会导致：

- 某些输入尺寸直接报错
- 推理阶段不够稳

#### 修改了哪里

- `unet_model.py`

#### 怎么改的

在模型外层加了一层兼容包装：

- 输入前自动 padding 到 16 的倍数
- 网络输出后裁剪回原始尺寸

#### 为什么这样改

- 保留 `PlainConvUNet` 本体不动
- 保证训练和推理都能接受非 16 倍数尺寸
- 避免未来更换数据时，因为尺寸不整齐而报错

#### 结果

当前模型对输入尺寸更稳，输出仍保持与原图一致的空间大小。

---

### 第三步：把模型选择逻辑改成以验证集为核心

#### 发现的问题

小数据集上最常见的问题不是“训练不动”，而是“训练得太好但泛化变差”。  
如果只看训练损失，很容易选到一个严重过拟合的模型。

#### 修改了哪里

- `train_with_val.py`

#### 怎么改的

- 使用训练集和验证集划分。
- 每轮都计算 `train_loss` 和 `val_loss`。
- 保存最优模型时，以 `val_loss` 最小为准。

#### 为什么这样改

验证集比训练集更能反映泛化能力。  
在样本少的情况下，必须用验证集来决定“哪个 checkpoint 值得保留”。

#### 结果

当前 `best_model.pth` 的选择标准是验证集表现，而不是训练集表现。

---

### 第四步：加入 early stopping，避免明显过拟合后继续白跑

#### 发现的问题

即使已经按验证集保存最优模型，如果训练继续跑很久，也会有两个问题：

- 浪费训练时间
- 日志里会持续出现越来越明显的过拟合趋势

#### 修改了哪里

- `train_with_val.py`

#### 怎么改的

加入了：

- `early_stopping_patience`
- `min_delta`

当验证集 loss 连续若干轮没有改善时，提前结束训练。

#### 为什么这样改

对于只有几十张图的数据集，没有必要把所有 epoch 都硬跑完。  
一旦验证集已经不再变好，继续训练通常只会加重过拟合。

#### 结果

训练会更快停止在相对合理的位置，最优模型仍然来自验证集最优 epoch。

---

### 第五步：缩小网络容量，解决“模型太重”的问题

#### 发现的问题

原始 U-Net 风格配置对当前数据规模来说偏大。  
对 30 张图的任务使用过重模型，过拟合风险很高。

#### 修改了哪里

- `unet_model.py`

#### 怎么改的

将特征通道从：

```python
(64, 128, 256, 512, 512)
```

缩小为：

```python
(32, 64, 128, 256, 256)
```

#### 为什么这样改

- 降低参数量
- 减少小数据集上的记忆能力
- 降低过拟合风险
- 同时保留 U-Net 的多尺度特征提取结构

#### 结果

模型更轻，更适合当前这个小样本分割任务。

---

### 第六步：去掉 `BatchNorm2d`

#### 发现的问题

当前项目默认 `batch_size=1`。  
在这种设置下，`BatchNorm2d` 的 batch 统计量不稳定，经常会拖累训练。

#### 修改了哪里

- `unet_model.py`

#### 怎么改的

将：

```python
norm_op=nn.BatchNorm2d
```

改为：

```python
norm_op=None
```

#### 为什么这样改

- 小 batch 下 `BatchNorm2d` 常常不是优势
- 当前数据又少，波动更明显
- 对这个任务，先去掉它比保留它更稳妥

#### 结果

模型结构更适应当前默认训练设置。

---

### 第七步：统一输入归一化到 `[0, 1]`

#### 发现的问题

之前输入图像是灰度 `0~255` 直接进网络，训练和推理的数值尺度不够规范。

#### 修改了哪里

- `dataset_with_val.py`
- `predict.py`

#### 怎么改的

训练和推理统一执行：

```python
image = image.astype(np.float32) / 255.0
```

标签仍保持二值形式：

- 背景 `0`
- 前景 `1`

#### 为什么这样改

- 让输入数值范围稳定
- 让优化器的学习率更容易设定
- 让训练和推理处理完全一致

#### 结果

数据管线更规范，训练更稳定。

---

### 第八步：增强数据增强策略

#### 发现的问题

原来的增强太弱，只靠简单翻转不足以支撑小样本泛化。

#### 修改了哪里

- `dataset_with_val.py`

#### 怎么改的

训练集增强现在包含：

- 水平翻转
- 垂直翻转
- `90/180/270` 度旋转
- 轻微亮度与对比度扰动

验证集仍然不做增强。

#### 为什么这样改

- 小数据集必须尽量增加有效变化
- 分割任务对方向变化和轻微亮度变化通常比较敏感
- 验证集必须保持干净，不能做增强

#### 结果

训练集分布更丰富，有助于提升泛化能力。

---

### 第九步：把损失函数从纯 BCE 改为 `BCE + Dice`

#### 发现的问题

单独使用 `BCEWithLogitsLoss` 时，模型更偏向逐像素分类，不一定最直接优化分割区域重叠质量。

分割任务里更常见、更有效的思路是：

- BCE 负责像素级稳定训练
- Dice 负责区域重叠质量

#### 修改了哪里

- `train_with_val.py`

#### 怎么改的

定义了：

```python
class BCEDiceLoss(nn.Module):
```

将：

- `BCEWithLogitsLoss`
- Dice loss

组合成一个联合损失。

#### 为什么这样改

- BCE 有利于优化稳定性
- Dice 更贴近分割任务本身
- 两者结合通常比单独 BCE 更适合二值分割

#### 结果

训练目标从“只优化逐像素 logits”变成“同时优化像素级正确性和区域重叠”。

---

### 第十步：把优化器从 `RMSprop` 改成 `AdamW`

#### 发现的问题

在这类较小数据、较轻网络的任务里，`AdamW` 通常更容易稳定训练，也更方便和规范的学习率调度结合。

#### 修改了哪里

- `train_with_val.py`

#### 怎么改的

将优化器改为：

```python
optim.AdamW(...)
```

并设置权重衰减：

```python
weight_decay=1e-4
```

#### 为什么这样改

- `AdamW` 对小样本任务通常更稳
- 与学习率 warmup 和 cosine decay 兼容性好
- decoupled weight decay 更规范

#### 结果

训练优化过程更现代化，也更容易调参。

---

### 第十一步：加入梯度裁剪

#### 发现的问题

在引入新的损失函数和学习率调度后，需要额外防止训练初期梯度波动过大。

#### 修改了哪里

- `train_with_val.py`

#### 怎么改的

每次反向传播后加入：

```python
torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
```

#### 为什么这样改

- 防止梯度异常放大
- 提高训练初期稳定性
- 和 warmup 结合时更稳

#### 结果

训练数值稳定性更好。

---

### 第十二步：将学习率调度改成规范的“逐步降低”

#### 发现的问题

之前做过 `ReduceLROnPlateau`，它是：

- 验证集不下降时才触发降学习率

这种方式可以用，但如果明确要求“让学习率逐步降低，并且要规范”，它还不够理想。

#### 修改了哪里

- `train_with_val.py`

#### 怎么改的

现在学习率调度改为两段式：

1. `LinearLR` warmup  
2. `CosineAnnealingLR` 平滑衰减

然后用：

```python
SequentialLR
```

把这两个调度器串起来。

当前默认参数：

- 初始学习率：`3e-4`
- warmup 轮数：`5`
- 最小学习率：`1e-6`

#### 为什么这样改

- warmup 能减轻训练初期不稳定
- cosine decay 能让学习率平滑下降
- 这是更标准、更规范的 epoch-based 学习率策略

#### 结果

学习率不再是“等触发再掉”，而是按训练进程逐步下降。

---

## 4. 当前代码结构

当前项目里关键文件如下。

### [unet_model.py](/home/Creeken/Desktop/machine-learning-test/Unet-final/unet_model.py)

作用：

- 直接基于 `PlainConvUNet` 定义模型
- 做输入 padding 和输出裁剪
- 提供统一入口 `build_model(...)`

当前核心特征：

- 使用 `PlainConvUNet`
- 轻量化通道配置 `(32, 64, 128, 256, 256)`
- 不使用 `BatchNorm2d`

### [dataset_with_val.py](/home/Creeken/Desktop/machine-learning-test/Unet-final/dataset_with_val.py)

作用：

- 读取图像和标签
- 划分训练集与验证集
- 对训练集做增强

当前核心特征：

- 输入归一化到 `[0,1]`
- 标签转换为 `0/1`
- 训练集增强，验证集不增强

### [train_with_val.py](/home/Creeken/Desktop/machine-learning-test/Unet-final/train_with_val.py)

作用：

- 完成训练与验证
- 按验证集 loss 选择最优模型
- 保存损失曲线

当前核心特征：

- `AdamW`
- `BCEDiceLoss`
- gradient clipping
- warmup + cosine learning rate decay
- early stopping

### [predict.py](/home/Creeken/Desktop/machine-learning-test/Unet-final/predict.py)

作用：

- 加载 `best_model.pth`
- 对测试集图像逐张预测
- 输出到 `result/`

当前核心特征：

- 与训练阶段相同的输入归一化
- 输出使用 `sigmoid`
- 阈值化为二值图

### [WORKLOG.md](/home/Creeken/Desktop/machine-learning-test/Unet-final/WORKLOG.md)

作用：

- 记录每一步代码修改
- 作为 git 历史之外的补充说明

---

## 5. 当前训练流程

推荐直接运行：

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python train_with_val.py
```

训练过程会做以下事情：

1. 划分训练集和验证集
2. 构建 `PlainConvUNet` 轻量分割模型
3. 使用 `BCEDiceLoss`
4. 使用 `AdamW`
5. 学习率先 warmup，再 cosine 衰减
6. 每轮计算训练损失和验证损失
7. 以验证集最优 loss 保存 `best_model.pth`
8. 验证集长期不改善时早停
9. 输出损失曲线到 `result/loss_curve_with_val.png`

---

## 6. 当前推理流程

运行：

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python predict.py
```

推理过程会：

1. 加载 `best_model.pth`
2. 读取测试图像
3. 转灰度并归一化到 `[0,1]`
4. 前向得到 logits
5. 经过 `sigmoid`
6. 以 `0.5` 阈值生成二值 mask
7. 保存到 `result/*_res.png`

---

## 7. 权重兼容性说明

这是一个非常重要的问题。

由于这次重构中修改了以下内容：

- 主体网络从手写 U-Net 改成 `PlainConvUNet`
- 通道数发生变化
- norm 设置发生变化

所以旧的 `best_model.pth` 与当前模型结构不兼容。  
这意味着：

- 旧权重不能继续直接用于当前模型
- 必须重新训练生成新的 `best_model.pth`

---

## 8. 为什么这些修改是合理的

如果把这次重构总结成一句话，就是：

这个项目原来的问题不是“完全不能跑”，而是“对于一个只有几十张图的小样本二值分割任务，网络、训练策略和数据处理都不够贴合实际”。

这次修改的总体原则是：

- 架构来源规范化：不再手写 U-Net，直接用 `PlainConvUNet`
- 模型规模合理化：减小模型容量，降低过拟合风险
- 训练目标合理化：按验证集选模型，不按训练集自我感动
- 数据处理规范化：输入归一化、增强增强、训练推理一致
- 优化策略现代化：`AdamW`、`BCE + Dice`、warmup、cosine decay、early stopping

这些调整不是为了“堆技巧”，而是为了让当前这个具体任务更稳定、更合理、更容易收敛到泛化更好的模型。

---

## 9. 当前建议

如果接下来继续优化，建议优先按下面顺序做：

1. 先用当前版本完整重新训练一次
2. 观察验证集 loss 曲线是否仍然明显早期过拟合
3. 如果仍然过拟合，再进一步减小模型，例如改成 `(16, 32, 64, 128, 256)`
4. 如果验证集波动很大，可以考虑固定随机种子并做多次划分比较
5. 如果需要更强分割质量，再考虑加入 IoU/Dice 指标记录，而不只看 loss

---

## 10. 变更记录入口

每一步修改都已经写入：

- [WORKLOG.md](/home/Creeken/Desktop/machine-learning-test/Unet-final/WORKLOG.md)

如果后续继续修改代码，应继续追加记录，而不是覆盖旧记录。
