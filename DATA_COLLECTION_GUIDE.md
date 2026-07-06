# 数据收集与整理指南（VLM部署前）

本文档说明如何在VLM部署完成前进行数据收集和组织工作。

## 🎯 工作流概览

```
┌─────────────────────────────────────────────────────────┐
│ 1️⃣ 收集原始数据                                         │
│  - 下载/组织世界参考图像 (worlds/)                     │
│  - 收集查询/候选图像 (queries/)                        │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ 2️⃣ 生成清单文件                                         │
│  - worlds.json                                           │
│  - queries_unlabeled.json 或 queries.json              │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ 3️⃣ 编写世界卡片 (world_cards.json)                      │
│  - 视觉风格特征                                        │
│  - 语义规则（允许/禁止属性）                           │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ 4️⃣ 验证和测试                                          │
│  - 检查文件格式                                        │
│  - 运行WorldDiffSim样式评分（不需要VLM）              │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ ⏳ 等待VLM部署完成                                      │
│  然后运行VLM属性提取和语义评估                        │
└─────────────────────────────────────────────────────────┘
```

## 📁 第1步：组织图像文件

### 1.1 世界参考图像结构
```
data/worlds/
├── Dragon Ball/
│   ├── 1-1.jpg
│   ├── 1-2.jpg
│   └── 1-3.jpg
├── Jujutsu Kaisen/
│   ├── 1-1.jpg
│   ├── 1-2.jpg
│   └── 1-3.jpg
└── My Hero Academia/
    ├── 1-1.jpg
    ├── 1-2.jpg
    └── 1-3.jpg
```

**关键要求：**
- 文件夹名称应该是**人可读的世界名称**
- 每个世界至少需要 1-3 张代表性图像
- 支持格式：`.jpg`, `.jpeg`, `.png`, `.webp`

### 1.2 查询图像结构
```
data/queries/
├── known/
│   ├── t1.jpg    # 标记为某个世界的角色
│   ├── t2.jpg
│   └── t3.jpg
└── unknown/
    ├── t4.jpg    # 未标记或不知道属于哪个世界
    ├── t5.jpg
    └── t6.jpg
```

**说明：**
- `known/`：已知属于某个世界的角色图像
- `unknown/`：未标记的或跨世界的角色图像

## 📝 第2步：自动生成清单文件

### 2.1 使用脚本生成基础清单

```bash
# 预览模式（不写入文件）
python scripts/prepare_data_manifests.py --dry_run

# 生成实际文件
python scripts/prepare_data_manifests.py
```

这会生成三个文件：
- `data/manifests/queries_unlabeled.json`
- `data/manifests/worlds.json`
- `data/manifests/world_cards.json`（需要手动编辑）

### 2.2 手动编辑 queries.json（可选）

如果你有标签信息，可以创建 `data/manifests/queries.json`：

```json
[
  {
    "character_id": "t1",
    "image_paths": ["data/queries/known/t1.jpg"],
    "gt_world_id": "dragon_ball",
    "gt_label": "compatible"
  },
  {
    "character_id": "t2",
    "image_paths": ["data/queries/known/t2.jpg"],
    "gt_world_id": "jujutsu_kaisen",
    "gt_label": "compatible"
  },
  {
    "character_id": "t4",
    "image_paths": ["data/queries/unknown/t4.jpg"]
    # 不需要gt_world_id和gt_label
  }
]
```

## 🎨 第3步：编写世界卡片

这是**最重要的一步**，定义VLM稍后会用到的语义规则。

### 3.1 编辑 world_cards.json

脚本生成的文件包含模板，需要填入实际内容：

```json
[
  {
    "world_id": "dragon_ball",
    "world_name": "Dragon Ball",
    "setting_summary": "一个充满武术和能量的经典冒险世界，集中于强大的战斗力和超自然能力。",
    
    "visual_style": {
      "line_style": "经典的80年代日本漫画线条风格，线条粗重而富有表现力",
      "color_palette": "鲜艳的原色，特别是蓝色、黄色和橙色",
      "character_proportion": "头身比例约为1:7，具有肌肉感的成年角色或年轻角色",
      "common_visual_elements": [
        "武道服和瑜伽裤",
        "能量光晕（气功波）",
        "多彩的头发",
        "战斗疤痕和伤口"
      ]
    },
    
    "semantic_rules": {
      "allowed_attributes": [
        "武道服",
        "战斗型姿态",
        "能量效果",
        "肌肉质感",
        "超人类特征",
        "中国风元素"
      ],
      
      "unlikely_attributes": [
        "现代商务服装",
        "高科技机械",
        "宫廷服装",
        "平和温柔的表情"
      ],
      
      "forbidden_attributes": [
        "魔法杖",
        "现代枪支",
        "宇宙飞船",
        "哥特式吸血鬼"
      ],
      
      "technology_level": "低科技 - 主要依靠武术和内在能量",
      "power_system": "气功/能量系统 - 通过修炼达到超越人类的力量",
      "common_scenes": [
        "武道馆",
        "荒野训练场",
        "竞技场",
        "山脉"
      ]
    }
  }
]
```

### 3.2 填写建议

**visual_style 部分：**
- 思考世界的美术风格：古老/现代、黑暗/明亮、写实/卡通
- 记录常见的配色方案
- 描述人物的典型比例和特征
- 列举常见的视觉元素（装备、效果、背景）

**semantic_rules 部分：**
- `allowed_attributes`：该世界中常见的、符合设定的属性
- `unlikely_attributes`：不是禁止但不太符合设定的属性
- `forbidden_attributes`：明显违反世界设定的属性
- `technology_level`：世界的技术发展水平
- `power_system`：力量体系（魔法/科技/武术等）
- `common_scenes`：常见的背景场景

### 3.3 参考示例

查看已有的示例：
```bash
cat data/demo/world_cards/demo_world_cards.json
cat data/manifests/world_cards.json
```

## ✅ 第4步：验证和测试

### 4.1 检查JSON格式

```bash
# 验证JSON文件格式
python -m json.tool data/manifests/queries_unlabeled.json > /dev/null && echo "✓ queries文件有效"
python -m json.tool data/manifests/worlds.json > /dev/null && echo "✓ worlds文件有效"
python -m json.tool data/manifests/world_cards.json > /dev/null && echo "✓ world_cards文件有效"
```

### 4.2 测试WorldDiffSim（样式评分）

在VLM部署前，可以先运行WorldDiffSim来评估样式相似性：

```bash
# 例如，使用CUTE数据集
python -u cute_main.py \
  --image_path "data/queries/" \
  --image_size 512 \
  --target_block "up_blocks" \
  --target_layer 0 \
  --target_step 600 \
  --similarity "cosine" \
  --seed 2334 \
  --metric "diffsim"
```

### 4.3 检查图像路径

```bash
# 验证所有引用的图像文件是否存在
python scripts/validate_data_manifests.py
```

如果这个脚本不存在，手动检查：
```bash
# 验证worlds中的图像
ls -la data/worlds/Dragon\ Ball/1-1.jpg

# 验证queries中的图像
ls -la data/queries/known/t1.jpg
```

## 📊 数据检查清单

在进行下一步之前，确保：

- [ ] 图像文件都在正确的文件夹中
- [ ] `queries_unlabeled.json` 包含所有查询图像
- [ ] `worlds.json` 包含所有世界和参考图像路径
- [ ] `world_cards.json` 中所有TODO项都已填写
- [ ] JSON文件格式有效（可用 `json.tool` 验证）
- [ ] 所有图像路径都能访问
- [ ] 已标记的queries具有正确的 `gt_world_id`

## ⏳ VLM部署后的工作流

VLM部署完成后，你可以继续：

### 1. 提取查询属性
```bash
python scripts/vlm_extract_query_attributes.py \
  --queries_manifest data/manifests/queries_unlabeled.json \
  --output_csv outputs/query_attributes.csv \
  --prompt_version "strict_structured_prompt_v2"
```

### 2. 计算语义评分
```bash
python scripts/score_worlddiffsim_semantic.py \
  --query_attributes outputs/query_attributes.csv \
  --world_cards data/manifests/world_cards.json
```

### 3. 融合样式和语义
```bash
python scripts/fuse_worlddiffsim_vlm.py \
  --style_scores outputs/worlddiffsim_scores.json \
  --semantic_scores outputs/semantic_scores.json \
  --output outputs/fused_ranking.json
```

## 🆘 常见问题

### Q: 没有现成的图像怎么办？
A: 你可以：
- 从公开的anime/manga数据集（如AnimeDataset）下载
- 使用生成模型（DiffSim、Midjourney等）生成
- 从已有的benchmark中参考

### Q: 需要多少个参考图像？
A: 最少需要1-3张代表该世界风格的参考图像。更多数据会提高精度。

### Q: 如何编写更好的world_cards？
A: 
- 参考类似的anime/manga设定资料
- 观看或阅读原作获得灵感
- 可以让多个人审核描述的准确性
- 从简单开始，逐步优化

### Q: 可以同时有多个数据集吗？
A: 可以。在 `data/manifests/` 中创建不同的manifest文件：
- `queries_anime1.json` 和 `queries_anime2.json`
- 然后在运行脚本时指定不同的manifest文件

### Q: 标记的queries和unlabeled的queries有什么区别？
A: 
- **queries.json**：有标签的查询，包含 `gt_world_id` 和 `gt_label`
- **queries_unlabeled.json**：无标签的查询，用于开放式排名

## 📚 相关文件参考

- [data/README.md](../data/README.md) - 详细的数据布局说明
- [README_worldcompat.md](../README_worldcompat.md) - 世界兼容性基准详解
- [scripts/vlm_extract_query_attributes.py](vlm_extract_query_attributes.py) - VLM属性提取脚本
- [scripts/score_worlddiffsim_semantic.py](score_worlddiffsim_semantic.py) - 语义评分脚本

## 💡 提示

- 定期commit你的数据清单文件到git
- 保持README和文档的更新
- 在改进world_cards时创建备份版本
- 考虑为每个世界创建一个小的validation集合来测试流程
