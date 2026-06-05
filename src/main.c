#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "iris_knn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

#define DEFAULT_DATA_PATH "data/iris-data.txt.txt"
#define MAX_DATA_PATH_LENGTH 512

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

static void init_console(void) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

static void wait_before_exit(int should_pause) {
#ifdef _WIN32
    if (!should_pause) {
        return;
    }

    printf("\n按回车键退出...");
    fflush(stdout);
    getchar();
#else
    (void)should_pause;
#endif
}

static int file_exists(const char *path) {
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        return 0;
    }

    fclose(file);
    return 1;
}

static int build_data_path_from_program(
    const char *program_name,
    char *data_path,
    size_t data_path_size
) {
    const char *last_backslash = strrchr(program_name, '\\');
    const char *last_slash = strrchr(program_name, '/');
    const char *last_separator;
    size_t directory_length;
    int written_length;

    if (last_backslash != NULL && last_slash != NULL) {
        last_separator = last_backslash > last_slash ? last_backslash : last_slash;
    } else {
        last_separator = last_backslash != NULL ? last_backslash : last_slash;
    }

    if (last_separator == NULL) {
        return 0;
    }

    directory_length = (size_t)(last_separator - program_name + 1);
    written_length = snprintf(
        data_path,
        data_path_size,
        "%.*s%s",
        (int)directory_length,
        program_name,
        DEFAULT_DATA_PATH
    );

    return written_length > 0 && (size_t)written_length < data_path_size;
}

static int load_dataset_for_program(
    const ProgramOptions *options,
    const char *program_name,
    IrisDataset *dataset
) {
    char fallback_data_path[MAX_DATA_PATH_LENGTH];

    if (strcmp(options->data_path, DEFAULT_DATA_PATH) != 0) {
        return load_dataset(options->data_path, dataset);
    }

    if (file_exists(DEFAULT_DATA_PATH)) {
        return load_dataset(DEFAULT_DATA_PATH, dataset);
    }

    if (!build_data_path_from_program(
            program_name,
            fallback_data_path,
            sizeof(fallback_data_path)
        )) {
        fprintf(stderr, "无法定位默认数据文件：%s\n", DEFAULT_DATA_PATH);
        return 0;
    }

    if (file_exists(fallback_data_path)) {
        return load_dataset(fallback_data_path, dataset);
    }

    fprintf(stderr, "无法打开数据文件：%s\n", DEFAULT_DATA_PATH);
    fprintf(stderr, "也没有找到程序目录下的数据文件：%s\n", fallback_data_path);
    fprintf(stderr, "请在项目根目录运行，或使用 --data 指定数据文件路径。\n");
    return 0;
}

static int should_pause_before_exit(int argc, char *argv[]) {
#ifdef _WIN32
    const char *program_name;

    if (argc <= 0 || argv[0] == NULL) {
        return 0;
    }

    program_name = argv[0];
    return strchr(program_name, '\\') != NULL || strchr(program_name, '/') != NULL;
#else
    (void)argc;
    (void)argv;
    return 0;
#endif
}

static int parse_options(int argc, char *argv[], ProgramOptions *options) {
    int index;

    options->data_path = DEFAULT_DATA_PATH;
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
    int pause_before_exit = should_pause_before_exit(argc, argv);

    init_console();

    parse_result = parse_options(argc, argv, &options);
    if (parse_result <= 0) {
        wait_before_exit(pause_before_exit);
        return parse_result == 0 ? 0 : 1;
    }

    init_dataset(&dataset);

    if (!load_dataset_for_program(&options, argv[0], &dataset)) {
        free_dataset(&dataset);
        wait_before_exit(pause_before_exit);
        return 1;
    }

    if (dataset.size < 2) {
        fprintf(stderr, "数据集样本数不足，至少需要 2 条样本。\n");
        free_dataset(&dataset);
        wait_before_exit(pause_before_exit);
        return 1;
    }

    shuffle_dataset(&dataset, options.seed);
    split_dataset(&dataset, options.test_ratio, &train_count, &test_count);

    if ((size_t)options.k > train_count) {
        fprintf(stderr, "K 值不能大于训练集样本数。\n");
        free_dataset(&dataset);
        wait_before_exit(pause_before_exit);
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
    wait_before_exit(pause_before_exit);
    return 0;
}
