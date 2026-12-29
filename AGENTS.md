# 项目指令

## 项目定位

- 本项目仅面向中国地质大学（武汉）计算机专业硕士学位论文写作，当前仓库仅收录第三章论文稿、配套附录与实验复现材料；不保留期刊投稿稿、审稿意见与修改计划。

## 代码库问答：先查 graphify 图

- 回答任何关于本项目的架构、文件关系、符号定义/调用、数据流问题前，先加载 `$graphify` skill，检查 `graphify-out/graph.json` 是否存在。
- 图存在时，用 `graphify query` / `def` / `callers` / `callees` / `chain` / `importers` / `outline` 查询，不要用 grep/rg 全文搜索；只读取命令返回的 `file:line` 行。
- 仅当图不存在、或代码改动后尚未重建（图过时）时，才退回文本搜索，并提醒运行 `/graphify --update`。
- 代码改动后运行 `graphify <path> --update` 保持图新鲜（或已装 post-commit hook 自动重建）。

## 回答末尾标注模型

- 每次回答末尾，单独一行输出本次使用的模型名，格式为 `模型：<模型名>`。
- 模型名取当前会话实际使用的模型；若会话未显式给出，按 `~/.codex/config.toml` 中的 `model` 值填写。不要臆造。
