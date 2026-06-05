#include "iris_knn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *data_path;
    int k;
    double test_ratio;
    unsigned int seed;
} ProgramOptions;

static void print_usage(const char *program_name) {
    printf("用法：%s [--data 数据文件] [--k K值] [--test-ratio 测试集比例] [--seed 随机种子]\n", program_name);
    printf("示例：%s --k 5 --test-ratio 0.2 --seed 42\n", program_name);
}

static int parse_options(int argc, char *argv[], ProgramOptions *options) {
    int index;

    options->data_path = "data/iris-data.txt.txt";
    options->k = 5;
    options->test_ratio = 0.2;
    options->seed = 42;

    for (index = 1; index < argc; index++) {
        if (strcmp(argv[index], "--data") == 0 && index + 1 < argc) {
            options->data_path = argv[++index];
        } else if (strcmp(argv[index], "--k") == 0 && index + 1 < argc) {
            options->k = atoi(argv[++index]);
        } else if (strcmp(argv[index], "--test-ratio") == 0 && index + 1 < argc) {
            options->test_ratio = atof(argv[++index]);
        } else if (strcmp(argv[index], "--seed") == 0 && index + 1 < argc) {
            options->seed = (unsigned int)strtoul(argv[++index], NULL, 10);
        } else if (strcmp(argv[index], "--help") == 0 || strcmp(argv[index], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "未知或不完整参数：%s\n", argv[index]);
            print_usage(argv[0]);
            return -1;
        }
    }

    if (options->k <= 0) {
        fprintf(stderr, "K 值必须为正整数。\n");
        return -1;
    }
    if (options->test_ratio <= 0.0 || options->test_ratio >= 1.0) {
        fprintf(stderr, "测试集比例必须在 0 到 1 之间。\n");
        return -1;
    }

    return 1;
}

static void print_result(
    const IrisDataset *dataset,
    size_t train_count,
    size_t test_count,
    int k,
    const EvaluationResult *result
) {
    int row;
    int col;

    printf("鸢尾花 KNN 分类结果\n");
    printf("数据集样本数：%zu\n", dataset->size);
    printf("训练集样本数：%zu\n", train_count);
    printf("测试集样本数：%zu\n", test_count);
    printf("K 值：%d\n", k);
    printf("预测准确数：%zu\n", result->correct_count);
    printf("预测准确率：%.2f%%\n\n", result->accuracy * 100.0);

    printf("混淆矩阵（行=真实类别，列=预测类别）：\n");
    printf("真实\\预测\t1\t2\t3\n");
    for (row = 0; row < IRIS_CLASS_COUNT; row++) {
        printf("%d\t\t", row + 1);
        for (col = 0; col < IRIS_CLASS_COUNT; col++) {
            printf("%d", result->confusion_matrix[row][col]);
            if (col < IRIS_CLASS_COUNT - 1) {
                printf("\t");
            }
        }
        printf("\n");
    }

    printf("\n类别说明：\n");
    for (row = 1; row <= IRIS_CLASS_COUNT; row++) {
        printf("%d：%s\n", row, label_name(row));
    }
}

int main(int argc, char *argv[]) {
    ProgramOptions options;
    IrisDataset dataset;
    size_t train_count;
    size_t test_count;
    EvaluationResult result;
    int parse_result;

    parse_result = parse_options(argc, argv, &options);
    if (parse_result <= 0) {
        return parse_result == 0 ? 0 : 1;
    }

    init_dataset(&dataset);

    if (!load_dataset(options.data_path, &dataset)) {
        free_dataset(&dataset);
        return 1;
    }

    if (dataset.size < 2) {
        fprintf(stderr, "数据集样本数不足，至少需要 2 条样本。\n");
        free_dataset(&dataset);
        return 1;
    }

    shuffle_dataset(&dataset, options.seed);
    split_dataset(&dataset, options.test_ratio, &train_count, &test_count);

    if ((size_t)options.k > train_count) {
        fprintf(stderr, "K 值不能大于训练集样本数。\n");
        free_dataset(&dataset);
        return 1;
    }

    result = evaluate_model(
        dataset.items,
        train_count,
        dataset.items + train_count,
        test_count,
        options.k
    );
    print_result(&dataset, train_count, test_count, options.k, &result);

    free_dataset(&dataset);
    return 0;
}
