# 第四章　面向多用户地质模型交互渲染的多 GPU 副本放置与帧时约束调度

本目录集中存放第四章的研究文档、文献物料和实验代码。第三章材料在仓库根目录的 [ch3/](../ch3/)。

## 文档

- [研究方案](docs/研究方案.md)
- [相关工作](docs/相关工作.md)
- [实验设计](docs/实验设计.md)
- [四卡实测](docs/四卡实测.md)
- [双历史对照](docs/历史图块判定.md)

## 物料

- [参考文献（BibTeX）](materials/参考文献.bib)
- [调度决策图（SVG）](materials/调度决策.svg)

## 代码

- [模型库代码](code/model-library/)：模型导出、场景构建、双副本实验与核验脚本
- [验证代码与记录](code/verification/)：两幅历史机会统计、区间表四卡核验、24 用户驻留回放及 CPU 复核
- [模型库清单](code/model-library/models.csv)
- [四卡实测记录](code/verification/区间实测/run.txt)

## 检查与重测

在仓库根目录执行：

```bash
make -C ch4 check
```

四卡实测的重测命令与输入说明见[四卡实测](docs/四卡实测.md)。第四章程序沿用第三章的渲染器与轨迹文件，相关路径均指向仓库内的 `ch3/`。
