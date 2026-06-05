# 鸢尾花分类项目

本项目根据《第 5 章 鸢尾花分类项目作业要求》完成，使用 C 语言实现 K 最邻近分类算法（KNN），对鸢尾花数据进行分类。程序会读取 `data` 文件夹中的数据，完成数据预处理、训练集和测试集划分、测试样本分类以及预测准确率评估。

## 项目结构

```text
flower_classify/
├── data/
│   └── iris-data.txt.txt     # 鸢尾花数据集
├── include/
│   └── iris_knn.h            # 数据结构和函数声明
├── src/
│   ├── iris_knn.c            # KNN 分类核心代码
│   └── main.c                # 程序入口
├── Makefile                  # 编译脚本
└── README.md
```

## 数据说明

数据文件每一行包含 5 列：

| 列数 | 属性名 | 说明 |
| --- | --- | --- |
| 1 | sepalLength | 花萼长度，单位 cm |
| 2 | sepalWidth | 花萼宽度，单位 cm |
| 3 | petalLength | 花瓣长度，单位 cm |
| 4 | petalWidth | 花瓣宽度，单位 cm |
| 5 | species | 鸢尾花类别 |

程序会把类别转换为数字标签：

| 数字 | 类别 |
| --- | --- |
| 1 | Iris Setosa（山鸢尾） |
| 2 | Iris Versicolor（变色鸢尾） |
| 3 | Iris Virginica（维尔吉尼亚鸢尾） |

## 算法流程

1. 读取 `data/iris-data.txt.txt` 数据集。
2. 将类别名称转换为数字标签，并使用固定随机种子打乱数据集。
3. 按比例划分训练集和测试集，默认测试集比例为 20%。
4. 对每个测试样本，使用前 4 个特征计算它到所有训练样本的欧氏距离。
5. 选取距离最近的 K 个训练样本，默认 `K=5`。
6. 根据少数服从多数原则得到预测类别。
7. 统计预测正确的数量，并计算准确率。

准确率计算公式：

```text
准确率 = 预测准确的个数 / 总测试样本数
```

## 运行方法

本项目只使用 C 标准库，不需要安装第三方依赖。建议使用支持 C11 的 GCC、Clang 或 MinGW 编译器。

如果系统安装了 `make`，在项目根目录运行：

```bash
make
./flower_classify
```

Windows 下使用 MinGW 时可以运行：

```bash
mingw32-make
flower_classify.exe
```

也可以直接使用 `gcc` 编译：

```bash
gcc -std=c11 -Wall -Wextra -O2 -Iinclude -o flower_classify src/main.c src/iris_knn.c -lm
./flower_classify
```

可以自定义参数：

```bash
./flower_classify --k 3 --test-ratio 0.2 --seed 42
```

参数说明：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data` | `data/iris-data.txt.txt` | 数据集路径 |
| `--k` | `5` | KNN 算法中的 K 值 |
| `--test-ratio` | `0.2` | 测试集比例 |
| `--seed` | `42` | 随机打乱数据集使用的种子 |

## 示例输出

```text
鸢尾花 KNN 分类结果
数据集样本数：150
训练集样本数：120
测试集样本数：30
K 值：5
预测准确数：29
预测准确率：96.67%
```

程序还会输出混淆矩阵，用于观察每个类别的预测情况。

## 作业要求对应情况

| 作业要求 | 完成位置 |
| --- | --- |
| 完成数据读入 | `load_dataset` |
| 完成数据集预处理 | `shuffle_dataset` |
| 完成训练集和测试集切分 | `split_dataset` |
| 完成测试集分类计算 | `predict_label`、`evaluate_model` |
| 完成预测准确度评估 | `evaluate_model`、`print_result` |
