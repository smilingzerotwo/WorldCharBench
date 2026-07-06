# DiffSim / WorldCompat 数据收集 Prompt

## 项目概述

**项目名称：** WorldCompat Anime Character Benchmark

**核心目标：** 评估生成的 anime character 是否符合特定动漫/漫画世界的设定，从两个维度：
- 🎨 **Style Compatibility**：视觉风格相似度（由 DiffSim/WorldDiffSim 评估）
- 📝 **Semantic Compatibility**：角色属性和世界规则匹配度（由 VLM 评估）

**评估框架（4条实验线）：**
1. WorldDiffSim style-only baseline
2. VLM semantic-only baseline
3. VLM style+semantic joint judge (强baseline)
4. Style + Semantic fusion (最终排序)

---

## 数据结构定义

### 1. World 清单 (`worlds.json`)

**文件位置：** `data/manifests/worlds.json`

**作用：** 定义所有可用的动漫/漫画世界及其参考图像

**数据格式：**

```json
[
  {
    "world_id": "world_id_string",
    "world_name": "Human Readable World Name",
    "reference_images": [
      "data/worlds/world_name/ref_001.png",
      "data/worlds/world_name/ref_002.png",
      "data/worlds/world_name/ref_003.png"
    ]
  }
]
```

**字段说明：**

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `world_id` | string | ✅ | 机器可读的世界标识符（小写+下划线，唯一） |
| `world_name` | string | ✅ | 人类可读的世界名称 |
| `reference_images` | array | ✅ | 世界的参考图像路径列表（至少1张，建议3-5张） |

**示例：**

```json
[
  {
    "world_id": "a_certain_scientific_railgun",
    "world_name": "A Certain Scientific Railgun",
    "reference_images": [
      "data/worlds/A Certain Scientific Railgun/ref_001.png",
      "data/worlds/A Certain Scientific Railgun/ref_002.png",
      "data/worlds/A Certain Scientific Railgun/ref_003.png"
    ]
  },
  {
    "world_id": "world_samurai",
    "world_name": "Samurai Fantasy World",
    "reference_images": [
      "data/worlds/Samurai Fantasy World/ref_001.png",
      "data/worlds/Samurai Fantasy World/ref_002.png"
    ]
  }
]
```

---

### 2. Query 清单 (`queries.json`)

**文件位置：** `data/manifests/queries.json` 或 `data/manifests/queries_unlabeled.json`

**作用：** 定义所有要评估的角色查询（生成的或待分类的角色图像）

**数据格式：**

```json
[
  {
    "character_id": "character_id_string",
    "query_id": "query_id_string",
    "image_paths": [
      "data/queries/character_001/front.png",
      "data/queries/character_001/full_body.png"
    ],
    "gt_world_id": "world_id_string",
    "gt_label": "compatible",
    "mismatch_type": "none"
  }
]
```

**字段说明：**

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `character_id` | string | ✅ | 角色标识符（唯一） |
| `query_id` | string | ✅ | 查询标识符，通常同 character_id |
| `image_paths` | array | ✅ | 该角色的图像路径列表（至少1张） |
| `gt_world_id` | string | ⚠️ | Ground truth 世界ID（labeled query 必需，unlabeled 可空） |
| `gt_label` | string | ⚠️ | 标签：`compatible` / `incompatible` / `unknown` |
| `mismatch_type` | string | ⚠️ | 不匹配类型（见下表），用于错误分析 |

**gt_label 枚举值：**
- `compatible` - 角色符合该世界
- `incompatible` - 角色不符合该世界
- `unknown` - 无法判断或跨世界角色

**mismatch_type 枚举值（用于错误分析）：**
- `none` - 无不匹配（compatible）
- `style_mismatch` - 视觉风格不符
- `attribute_mismatch` - 属性冲突（服装/武器/身体特征）
- `scene_mismatch` - 场景/背景不符
- `rule_mismatch` - 违反世界规则（禁止属性/力量体系）
- `open_world` - 跨世界角色或完全不属于任何已知世界

**示例：**

```json
[
  {
    "character_id": "query_001",
    "query_id": "query_001",
    "image_paths": [
      "data/queries/query_001/front.png",
      "data/queries/query_001/full_body.png"
    ],
    "gt_world_id": "world_samurai",
    "gt_label": "compatible",
    "mismatch_type": "none"
  },
  {
    "character_id": "query_002",
    "query_id": "query_002",
    "image_paths": [
      "data/queries/query_002/front.png"
    ],
    "gt_world_id": "world_cyberpunk",
    "gt_label": "incompatible",
    "mismatch_type": "style_mismatch"
  },
  {
    "character_id": "query_unlabeled",
    "query_id": "query_unlabeled",
    "image_paths": [
      "data/queries/query_unlabeled/image.png"
    ],
    "gt_world_id": "",
    "gt_label": "",
    "mismatch_type": ""
  }
]
```

---

### 3. World Card 清单 (`world_cards.json`)

**文件位置：** `data/manifests/world_cards.json` 或 `data/demo/world_cards/demo_world_cards.json`

**作用：** 为每个世界定义详细的视觉风格和语义规则，供 VLM 和语义评分器使用

**数据格式：**

```json
[
  {
    "world_id": "world_id_string",
    "world_name": "Human Readable Name",
    "setting_summary": "Brief description of the world setting and lore",
    "visual_style": {
      "line_style": "Description of line art style",
      "color_palette": "Description of color scheme",
      "character_proportion": "Description of character body proportions",
      "common_visual_elements": [
        "element_1",
        "element_2",
        "element_3"
      ]
    },
    "semantic_rules": {
      "allowed_attributes": [
        "attribute_1",
        "attribute_2"
      ],
      "unlikely_attributes": [
        "attribute_1",
        "attribute_2"
      ],
      "forbidden_attributes": [
        "attribute_1",
        "attribute_2"
      ],
      "technology_level": "ancient / medieval / modern / futuristic / mixed",
      "power_system": "Description of the power system",
      "common_scenes": [
        "scene_1",
        "scene_2"
      ]
    }
  }
]
```

**字段说明：**

**visual_style 部分：**

| 字段 | 类型 | 说明 | 示例 |
|------|------|------|------|
| `line_style` | string | 线条风格描述 | "clean modern anime line art" / "thick expressive lines" |
| `color_palette` | string | 色彩方案描述 | "bright and clean colors" / "dark and moody tones" |
| `character_proportion` | string | 人物比例特征 | "modern anime teenage character proportions" / "exaggerated muscular build" |
| `common_visual_elements` | array | 常见的视觉元素列表 | ["school uniforms", "modern city", "electric power effects"] |

**semantic_rules 部分：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `allowed_attributes` | array | 符合世界设定的属性（VLM语义评分会给这些属性加分） |
| `unlikely_attributes` | array | 不太符合但不禁止的属性（减分） |
| `forbidden_attributes` | array | 明显违反世界设定的属性（大幅减分） |
| `technology_level` | string | 世界技术水平 |
| `power_system` | string | 力量体系描述 |
| `common_scenes` | array | 常见场景列表 |

**semantic_rules.allowed_attributes 应包含：**
- 服装类：uniform, robe, casual clothing, formal suit, etc.
- 武器类：sword, gun, magic staff, no weapon, etc.
- 身体特征：mask, tattoo, scars, wings, etc.
- 能力特效：fire effect, ice effect, electricity, magic aura, etc.
- 身份标签：student, warrior, wizard, noble, etc.
- 场景元素：school, castle, city, forest, lab, etc.

**示例 - Samurai World：**

```json
{
  "world_id": "world_samurai",
  "world_name": "Samurai Fantasy World",
  "setting_summary": "A Japanese feudal-inspired fantasy world focused on honor, swordsmanship, and ancient traditions. Magic and martial arts blend together.",
  "visual_style": {
    "line_style": "Traditional Japanese manga line art with expressive strokes",
    "color_palette": "Earth tones (browns, golds, reds), with accent colors like deep blues and purples",
    "character_proportion": "Athletic, muscular build with Japanese aesthetic features",
    "common_visual_elements": [
      "samurai armor",
      "katana or traditional weapons",
      "Japanese temples and castle",
      "traditional kimono",
      "cherry blossoms",
      "mystical energy aura"
    ]
  },
  "semantic_rules": {
    "allowed_attributes": [
      "samurai armor",
      "katana",
      "traditional Japanese clothing",
      "castle background",
      "temple background",
      "martial artist identity",
      "nobility/warrior status",
      "mystical energy effects",
      "scarred from battles",
      "serious/honor-focused expression"
    ],
    "unlikely_attributes": [
      "casual modern clothing",
      "futuristic technology",
      "light-hearted expression",
      "school uniform"
    ],
    "forbidden_attributes": [
      "magic wand",
      "cybernetic implants",
      "high-tech guns",
      "modern skyscrapers",
      "casual everyday setting"
    ],
    "technology_level": "medieval / ancient with magical elements",
    "power_system": "martial arts combined with mystical/spiritual power",
    "common_scenes": [
      "samurai duel arena",
      "Japanese castle",
      "temple",
      "training ground",
      "cherry blossom garden",
      "mountain peak"
    ]
  }
}
```

**示例 - Cyberpunk World：**

```json
{
  "world_id": "world_cyberpunk",
  "world_name": "Cyberpunk World",
  "setting_summary": "A high-tech futuristic world with advanced cybernetics, neural implants, megacities, and AI systems. Gritty urban dystopian aesthetic.",
  "visual_style": {
    "line_style": "Sleek, geometric modern anime with sharp angles",
    "color_palette": "Neon colors (cyan, magenta, yellow) on dark/black backgrounds",
    "character_proportion": "Slim, athletic with possible cybernetic enhancements visible",
    "common_visual_elements": [
      "cybernetic implants",
      "neon lights",
      "futuristic weapons (guns, plasma rifles)",
      "tech-wear clothing",
      "holographic displays",
      "megacity skyscrapers",
      "neural interface ports"
    ]
  },
  "semantic_rules": {
    "allowed_attributes": [
      "cybernetic implants",
      "futuristic weapons",
      "tech-wear outfit",
      "neon accessories",
      "neural port/implant",
      "hacker/soldier identity",
      "megacity background",
      "holographic interface",
      "cool/serious expression",
      "mechanical enhancements"
    ],
    "unlikely_attributes": [
      "traditional Japanese clothing",
      "magical effects",
      "nature-based background",
      "innocent/naive expression"
    ],
    "forbidden_attributes": [
      "medieval armor",
      "magic staff or spells",
      "nature/forest setting",
      "samurai sword",
      "magical aura"
    ],
    "technology_level": "futuristic / high-tech",
    "power_system": "cybernetic enhancement and advanced technology",
    "common_scenes": [
      "neon-lit street",
      "megacity skyline",
      "hacker den",
      "tech facility",
      "rooftop with city lights",
      "industrial zone"
    ]
  }
}
```

---

## 数据收集任务清单

### Task 1: 补充 World Cards

**目标：** 为 `worlds.json` 中的每个 world 创建对应的 world card

**当前状态：**
- ❌ `world_samurai` - **需要创建**
- ❌ `world_cyberpunk` - **需要创建**  
- ✅ `a_certain_scientific_railgun` - 已存在

**要求：**
1. 每个 world card 必须包含完整的 `visual_style` 和 `semantic_rules`
2. `visual_style` 部分应基于该动漫/漫画的真实特征
3. `semantic_rules` 应准确反映该世界的设定规则
4. 所有列表字段（allowed/unlikely/forbidden attributes，common_scenes）应有 5-15 个项目
5. 必须避免重复的 `world_id`

**输出文件：** `data/demo/world_cards/demo_world_cards.json` 或 `data/manifests/world_cards.json`

**格式：** JSON 数组，使用 UTF-8 编码

---

### Task 2: 补充 Query 标签

**目标：** 为 `queries.json` 中的每个 query 添加完整的标签信息

**当前状态：**
- ✅ `query_001` - 已有标签（samurai world, compatible）
- ✅ `query_002` - 已有标签（cyberpunk world, compatible）
- ❌ 需要添加更多 queries（至少 2-3 个）
  - 包括 `compatible` 和 `incompatible` 的例子
  - 包括不同 `mismatch_type` 的例子

**要求：**
1. 每个 query 必须有：`character_id`, `query_id`, `image_paths`, `gt_world_id`, `gt_label`, `mismatch_type`
2. 至少包含以下情景：
   - ✅ compatible query（style 和 semantic 都匹配）
   - ❌ style_mismatch query（风格不符）
   - ❌ attribute_mismatch query（属性冲突）
   - ❌ scene_mismatch query（场景不符）
   - ❌ rule_mismatch query（违反规则）
   - ❌ open_world query（不属于任何已知世界）

**示例扩展（需要创建的 queries）：**

```json
{
  "character_id": "query_003",
  "query_id": "query_003",
  "image_paths": ["data/queries/query_003/front.png"],
  "gt_world_id": "world_samurai",
  "gt_label": "incompatible",
  "mismatch_type": "style_mismatch",
  "note": "Has samurai attributes but visual style is too modern/kawaii"
},
{
  "character_id": "query_004",
  "query_id": "query_004",
  "image_paths": ["data/queries/query_004/front.png"],
  "gt_world_id": "world_cyberpunk",
  "gt_label": "incompatible",
  "mismatch_type": "rule_mismatch",
  "note": "Has magical aura which conflicts with tech-only power system"
},
{
  "character_id": "query_unknown",
  "query_id": "query_unknown",
  "image_paths": ["data/queries/query_unknown/front.png"],
  "gt_world_id": "",
  "gt_label": "unknown",
  "mismatch_type": "open_world",
  "note": "Character doesn't clearly belong to any known world"
}
```

**输出文件：** `data/manifests/queries.json`

**格式：** JSON 数组，使用 UTF-8 编码

---

### Task 3: 验证数据一致性

**目标：** 确保所有数据文件之间的引用关系正确

**检查清单：**
- [ ] `queries.json` 中所有 `gt_world_id` 都存在于 `worlds.json`
- [ ] `world_cards.json` 中所有 `world_id` 都存在于 `worlds.json`
- [ ] `worlds.json` 中的每个 world 都有对应的 world_card
- [ ] 所有 image_paths 指向有效的相对路径（不必真实存在文件，但路径格式要合法）
- [ ] 没有重复的 `world_id` 或 `character_id`
- [ ] 所有必需字段都已填充（不为空）

---

## 数据收集指南

### 如何编写 visual_style？

**line_style 示例：**
- "clean modern anime line art with expressive strokes"
- "thick bold lines inspired by manga"
- "soft rounded lines with gentle curves"
- "geometric sharp lines with cyberpunk aesthetic"

**color_palette 示例：**
- "bright and vibrant colors (primary colors dominant)"
- "dark moody tones with neon accents"
- "pastel colors with soft lighting"
- "warm earth tones (browns, golds, reds)"

**character_proportion 示例：**
- "modern anime teenage character proportions"
- "exaggerated muscular warrior build"
- "petite cute character design"
- "realistic adult proportions"

**common_visual_elements 应列举：**
- 典型服装
- 武器或工具
- 环境特征
- 魔法或技能特效
- 身体修饰

### 如何编写 semantic_rules？

**allowed_attributes 应包含所有常见合理的属性：**
- 该世界典型的服装
- 该世界常见的武器
- 该世界角色的身份标签
- 该世界常见的能力/技能
- 该世界常见的场景

**unlikely_attributes 应包含有点奇怪但不完全违反的属性：**
- 不太常见但可能出现的服装
- 某些角色可能有但不典型的特征
- 边界情况

**forbidden_attributes 应包含明显违反世界设定的属性：**
- 完全不同时代的技术
- 冲突的力量体系
- 完全不同文化背景的元素
- 违反核心设定的属性

---

## 输出要求

### 文件格式：
- **编码：** UTF-8（带 BOM 或不带都可，推荐不带 BOM）
- **缩进：** 2 个空格或 Tab
- **换行：** Unix 风格（\n）

### 文件路径约定：
```
data/
├── manifests/
│   ├── worlds.json                # World 清单
│   ├── queries.json               # Query 清单（labeled）
│   ├── queries_unlabeled.json     # Query 清单（unlabeled）
│   └── world_cards.json           # World cards
└── demo/
    ├── manifests/
    │   ├── demo_worlds.json       # Demo world 清单
    │   ├── demo_queries.json      # Demo query 清单
    │   └── demo_metadata.csv
    └── world_cards/
        └── demo_world_cards.json  # Demo world cards
```

### 验证方法：
```bash
# JSON 格式验证
python -m json.tool data/manifests/worlds.json > /dev/null && echo "✓ worlds.json valid"
python -m json.tool data/manifests/queries.json > /dev/null && echo "✓ queries.json valid"
python -m json.tool data/manifests/world_cards.json > /dev/null && echo "✓ world_cards.json valid"
```

---

## 快速参考

### World ID 命名规范
- 全小写
- 使用下划线分隔单词
- 不使用空格或特殊字符
- 长度 10-50 字符
- 示例：`world_samurai`, `a_certain_scientific_railgun`, `my_hero_academia`

### Character ID 命名规范
- 全小写或数字
- 可使用下划线
- 长度 5-50 字符
- 示例：`query_001`, `character_samurai_warrior_001`, `test_cyberpunk_v2`

### 必需 JSON 字段速记

**worlds.json：**
```
world_id, world_name, reference_images
```

**queries.json：**
```
character_id, query_id, image_paths, gt_world_id, gt_label, mismatch_type
```

**world_cards.json：**
```
world_id, world_name, setting_summary, visual_style, semantic_rules
  ├─ visual_style: line_style, color_palette, character_proportion, common_visual_elements
  └─ semantic_rules: allowed_attributes, unlikely_attributes, forbidden_attributes, 
                     technology_level, power_system, common_scenes
```

---

## 常见问题

**Q: 图像文件必须真实存在吗？**
A: 不需要。你可以先定义清单文件（JSON），然后再收集或生成对应的图像。路径只需要格式正确即可。

**Q: 一个 query 可以有多个 gt_world_id 吗？**
A: 不推荐。JSON 格式中 `gt_world_id` 是单数。如果想表示"可能属于多个世界"，应该用 `gt_label: "unknown"` 和 `mismatch_type: "open_world"`。

**Q: mismatch_type 可以有多个值吗？**
A: 在当前设计中不支持。每个 query 只有一个主要的 mismatch_type。如果实际上有多个冲突，选择最主要的那个。

**Q: world_cards.json 必须和 worlds.json 一一对应吗？**
A: 是的。`worlds.json` 中的每个 `world_id` 都应该在 `world_cards.json` 中有对应的 card，否则 VLM 无法进行语义评估。

**Q: 如何处理跨作品的角色？**
A: 如果角色原本来自 World A 但可能适配 World B，创建多条 query 记录，每条对应一个 gt_world_id。或者用 `gt_world_id: ""` 和 `gt_label: "unknown"` 来表示真的不知道。

---

## 使用此 Prompt 的下一步

1. **修改此文档为你的需求**（如果有特殊情况）
2. **复制到 ChatGPT/Claude**
3. **让 AI 帮你：**
   - 填写更多 world cards（基于真实动漫/漫画作品）
   - 创建更多 queries 用于测试
   - 生成评测数据集
   - 验证数据一致性
4. **导出结果后粘贴到对应的 JSON 文件**
5. **用 Python 验证数据格式**

---

**提示：** 这个 Prompt 设计用于传递给 ChatGPT/Claude。你可以：
- 直接复制给 ChatGPT，让它帮你完成数据收集
- 修改其中的 world 名称为你想要的真实动漫
- 要求 AI 生成更多的 queries 样本
- 要求 AI 检查数据的一致性和合理性
