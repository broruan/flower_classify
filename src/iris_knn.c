#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "iris_knn.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    double distance;
    int label;
} Neighbor;

static int ensure_capacity(IrisDataset *dataset, size_t needed_capacity) {
    IrisSample *new_items;
    size_t new_capacity;

    if (dataset->capacity >= needed_capacity) {
        return 1;
    }

    new_capacity = dataset->capacity == 0 ? 32 : dataset->capacity * 2;
    while (new_capacity < needed_capacity) {
        new_capacity *= 2;
    }

    new_items = (IrisSample *)realloc(dataset->items, new_capacity * sizeof(IrisSample));
    if (new_items == NULL) {
        return 0;
    }

    dataset->items = new_items;
    dataset->capacity = new_capacity;
    return 1;
}

static char *trim_newline(char *text) {
    size_t length = strlen(text);
    while (length > 0 && (text[length - 1] == '\n' || text[length - 1] == '\r')) {
        text[length - 1] = '\0';
        length--;
    }
    return text;
}

static int species_to_label(const char *species) {
    if (strcmp(species, "Iris-setosa") == 0) {
        return 1;
    }
    if (strcmp(species, "Iris-versicolor") == 0) {
        return 2;
    }
    if (strcmp(species, "Iris-virginica") == 0) {
        return 3;
    }
    return 0;
}

static double euclidean_distance(const IrisSample *sample_a, const IrisSample *sample_b) {
    double sum = 0.0;
    int index;

    for (index = 0; index < IRIS_DIMENSION; index++) {
        double diff = sample_a->features[index] - sample_b->features[index];
        sum += diff * diff;
    }

    return sqrt(sum);
}

static int compare_neighbor(const void *left, const void *right) {
    const Neighbor *a = (const Neighbor *)left;
    const Neighbor *b = (const Neighbor *)right;

    if (a->distance < b->distance) {
        return -1;
    }
    if (a->distance > b->distance) {
        return 1;
    }
    return a->label - b->label;
}

void init_dataset(IrisDataset *dataset) {
    dataset->items = NULL;
    dataset->size = 0;
    dataset->capacity = 0;
}

void free_dataset(IrisDataset *dataset) {
    free(dataset->items);
    dataset->items = NULL;
    dataset->size = 0;
    dataset->capacity = 0;
}

int load_dataset(const char *path, IrisDataset *dataset) {
    FILE *file;
    char line[IRIS_MAX_LINE_LENGTH];
    int line_number = 0;

    file = fopen(path, "r");
    if (file == NULL) {
        fprintf(stderr, "无法打开数据文件：%s\n", path);
        return 0;
    }

    while (fgets(line, sizeof(line), file) != NULL) {
        IrisSample sample;
        char *token;
        int feature_index;

        line_number++;
        trim_newline(line);

        if (line[0] == '\0') {
            continue;
        }

        token = strtok(line, ",");
        for (feature_index = 0; feature_index < IRIS_DIMENSION; feature_index++) {
            char *endptr;
            if (token == NULL) {
                fprintf(stderr, "第 %d 行数据列数不足。\n", line_number);
                fclose(file);
                return 0;
            }

            errno = 0;
            sample.features[feature_index] = strtod(token, &endptr);
            if (errno != 0 || endptr == token || *endptr != '\0') {
                fprintf(stderr, "第 %d 行存在非法特征值：%s\n", line_number, token);
                fclose(file);
                return 0;
            }

            token = strtok(NULL, ",");
        }

        if (token == NULL) {
            fprintf(stderr, "第 %d 行缺少类别字段。\n", line_number);
            fclose(file);
            return 0;
        }

        sample.label = species_to_label(token);
        if (sample.label == 0) {
            fprintf(stderr, "第 %d 行存在未知类别：%s\n", line_number, token);
            fclose(file);
            return 0;
        }

        if (strtok(NULL, ",") != NULL) {
            fprintf(stderr, "第 %d 行数据列数过多。\n", line_number);
            fclose(file);
            return 0;
        }

        if (!ensure_capacity(dataset, dataset->size + 1)) {
            fprintf(stderr, "内存不足，无法保存数据集。\n");
            fclose(file);
            return 0;
        }

        dataset->items[dataset->size] = sample;
        dataset->size++;
    }

    fclose(file);

    if (dataset->size == 0) {
        fprintf(stderr, "数据集为空。\n");
        return 0;
    }

    return 1;
}

void shuffle_dataset(IrisDataset *dataset, unsigned int seed) {
    size_t index;

    srand(seed);
    if (dataset->size < 2) {
        return;
    }

    for (index = dataset->size - 1; index > 0; index--) {
        size_t random_index = (size_t)(rand() % (int)(index + 1));
        IrisSample temp = dataset->items[index];
        dataset->items[index] = dataset->items[random_index];
        dataset->items[random_index] = temp;
    }
}

void split_dataset(
    const IrisDataset *dataset,
    double test_ratio,
    size_t *train_count,
    size_t *test_count
) {
    size_t calculated_test_count = (size_t)(dataset->size * test_ratio + 0.5);

    if (calculated_test_count == 0) {
        calculated_test_count = 1;
    }
    if (calculated_test_count >= dataset->size) {
        calculated_test_count = dataset->size - 1;
    }

    *train_count = dataset->size - calculated_test_count;
    *test_count = calculated_test_count;
}

int predict_label(
    const IrisSample *train_samples,
    size_t train_count,
    const IrisSample *test_sample,
    int k
) {
    Neighbor *neighbors;
    int label_count[IRIS_CLASS_COUNT] = {0};
    double distance_sum[IRIS_CLASS_COUNT] = {0.0};
    int best_label = 1;
    int label;
    size_t index;

    if (k <= 0 || (size_t)k > train_count) {
        return 0;
    }

    neighbors = (Neighbor *)malloc(train_count * sizeof(Neighbor));
    if (neighbors == NULL) {
        return 0;
    }

    for (index = 0; index < train_count; index++) {
        neighbors[index].distance = euclidean_distance(test_sample, &train_samples[index]);
        neighbors[index].label = train_samples[index].label;
    }

    qsort(neighbors, train_count, sizeof(Neighbor), compare_neighbor);

    for (index = 0; index < (size_t)k; index++) {
        int label_index = neighbors[index].label - 1;
        label_count[label_index]++;
        distance_sum[label_index] += neighbors[index].distance;
    }

    for (label = 2; label <= IRIS_CLASS_COUNT; label++) {
        int current_index = label - 1;
        int best_index = best_label - 1;
        if (label_count[current_index] > label_count[best_index]) {
            best_label = label;
        } else if (label_count[current_index] == label_count[best_index]
            && distance_sum[current_index] < distance_sum[best_index]) {
            best_label = label;
        }
    }

    free(neighbors);
    return best_label;
}

EvaluationResult evaluate_model(
    const IrisSample *train_samples,
    size_t train_count,
    const IrisSample *test_samples,
    size_t test_count,
    int k
) {
    EvaluationResult result;
    size_t index;
    int row;
    int col;

    result.accuracy = 0.0;
    result.correct_count = 0;
    result.total_count = test_count;

    for (row = 0; row < IRIS_CLASS_COUNT; row++) {
        for (col = 0; col < IRIS_CLASS_COUNT; col++) {
            result.confusion_matrix[row][col] = 0;
        }
    }

    for (index = 0; index < test_count; index++) {
        int predicted_label = predict_label(train_samples, train_count, &test_samples[index], k);
        int true_label = test_samples[index].label;

        if (predicted_label >= 1 && predicted_label <= IRIS_CLASS_COUNT) {
            result.confusion_matrix[true_label - 1][predicted_label - 1]++;
        }
        if (predicted_label == true_label) {
            result.correct_count++;
        }
    }

    if (test_count > 0) {
        result.accuracy = (double)result.correct_count / (double)test_count;
    }

    return result;
}

const char *label_name(int label) {
    switch (label) {
        case 1:
            return "Iris Setosa（山鸢尾）";
        case 2:
            return "Iris Versicolor（变色鸢尾）";
        case 3:
            return "Iris Virginica（维尔吉尼亚鸢尾）";
        default:
            return "未知类别";
    }
}
