# 鸢尾花分类作业

这是第 5 章的鸢尾花分类项目。代码使用 C 语言实现 KNN（K 最邻近）分类算法，数据文件放在 `data` 目录下。

程序完成的内容：

- 读取鸢尾花数据；
- 把花的类别转换成数字标签；
- 打乱数据集；
- 划分训练集和测试集；
- 使用欧氏距离进行 KNN 分类；
- 输出测试集准确率和混淆矩阵。

## 目录说明

```text
flower_classify/
|-- data/
|   `-- iris-data.txt.txt
|-- include/
|   `-- iris_knn.h
|-- src/
|   |-- iris_knn.c
|   `-- main.c
|-- .gitignore
`-- README.md
```

## 数据格式

`data/iris-data.txt.txt` 中每行是一条样本，共 5 列：

```text
花萼长度,花萼宽度,花瓣长度,花瓣宽度,类别
```

例如：

```text
5.1,3.5,1.4,0.2,Iris-setosa
```

程序中类别对应关系为：

```text
1 -> Iris Setosa（山鸢尾）
2 -> Iris Versicolor（变色鸢尾）
3 -> Iris Virginica（维尔吉尼亚鸢尾）
```

## 编译方法

本项目不使用 Makefile，直接用 gcc 编译即可。

Windows（MinGW）：

```bash
gcc -std=c11 -Wall -Wextra -O2 -Iinclude -o flower_classify.exe src/main.c src/iris_knn.c -lm
```

Linux / macOS：

```bash
gcc -std=c11 -Wall -Wextra -O2 -Iinclude -o flower_classify src/main.c src/iris_knn.c -lm
```

说明：代码里用到了 `sqrt` 函数，Linux / macOS 下一般需要在命令最后加 `-lm`。

## 运行方法

建议先打开命令行，进入项目根目录后运行程序，这样可以看到完整输出。
程序在 Windows 下会自动把控制台输出设置为 UTF-8，避免中文乱码。

Windows：

```bash
cd D:\assignment\flower_classify
flower_classify.exe
```

Linux / macOS：

```bash
cd /path/to/flower_classify
./flower_classify
```

如果在 Windows 下直接双击 `flower_classify.exe`，程序结束前会提示“按回车键退出”，这样窗口不会马上关闭。

如果不是在项目根目录运行，程序会自动尝试读取 exe 所在目录下的 `data/iris-data.txt.txt`。

默认参数：

```text
数据文件：data/iris-data.txt.txt
K 值：5
测试集比例：0.2
随机种子：42
```

也可以自己指定参数：

```bash
flower_classify.exe --k 3 --test-ratio 0.2 --seed 10
```

如果要指定数据文件路径：

```bash
flower_classify.exe --data data/iris-data.txt.txt
```

## 输出内容

程序运行后会输出：

- 数据集样本数；
- 训练集样本数；
- 测试集样本数；
- K 值；
- 预测准确数；
- 预测准确率；
- 混淆矩阵；
- 类别说明。

输出示例：

```text
鸢尾花 KNN 分类结果
数据集样本数：150
训练集样本数：120
测试集样本数：30
K 值：5
预测准确数：29
预测准确率：96.67%
```

## 主要函数

| 函数名 | 作用 |
| --- | --- |
| `load_dataset` | 读取数据文件 |
| `shuffle_dataset` | 打乱数据集 |
| `split_dataset` | 划分训练集和测试集 |
| `predict_label` | 对单个测试样本分类 |
| `evaluate_model` | 统计测试集准确率 |

准确率计算公式：

```text
准确率 = 预测正确的样本数 / 测试集样本总数
```
