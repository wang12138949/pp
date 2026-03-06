# PP Graph CGAN (WGAN-GP)

用于 **PP 接枝极性单体** 条件分子生成的图条件 GAN 训练脚本：`train_pp_graph_cgan.py`。

## 三大核心组件

1. **ConditionEncoder**
   - 2 层 MLP
   - 输入 11 维条件向量，输出 64 维条件嵌入
   - 条件嵌入同步送入生成器和判别器

2. **Generator**
   - 使用 TorchDrug 官方 `GCGAN` 作为图生成骨干
   - 输入拼接向量：`[z(64), cond_emb(64)]`
   - 输出分子图（由 GCGAN 生成）

3. **Discriminator**
   - 3 层 GCN (`GraphConv`) 提取图特征
   - 图全局特征与条件嵌入拼接后送入 MLP
   - 输出综合评分（真实性 + 条件匹配）

## 训练目标

- 采用 **WGAN-GP**：
  - `L_D = E[D(fake)] - E[D(real)] + λ * GP`
  - `L_G = -E[D(fake)]`
- 通过梯度惩罚增强训练稳定性，缓解模式崩溃，提升生成多样性。

## 数据路径

默认读取：
- `pp_grafting_monomers_final.csv`（需包含 `smiles` 列）
- `conditions_final.pt`（条件张量）

## 运行

```bash
python train_pp_graph_cgan.py \
  --smiles_csv pp_grafting_monomers_final.csv \
  --conditions_pt conditions_final.pt \
  --epochs 100 \
  --batch_size 32
```

模型 checkpoint 输出到 `checkpoints/`。
