#ifndef IRIS_KNN_H
#define IRIS_KNN_H

#include <stddef.h>

#define IRIS_DIMENSION 4
#define IRIS_CLASS_COUNT 3
#define IRIS_MAX_LINE_LENGTH 256

typedef struct {
    double features[IRIS_DIMENSION];
    int label;
} IrisSample;

typedef struct {
    IrisSample *items;
    size_t size;
    size_t capacity;
} IrisDataset;

typedef struct {
    double accuracy;
    size_t correct_count;
    size_t total_count;
    int confusion_matrix[IRIS_CLASS_COUNT][IRIS_CLASS_COUNT];
} EvaluationResult;

void init_dataset(IrisDataset *dataset);
void free_dataset(IrisDataset *dataset);
int load_dataset(const char *path, IrisDataset *dataset);
void shuffle_dataset(IrisDataset *dataset, unsigned int seed);
void split_dataset(
    const IrisDataset *dataset,
    double test_ratio,
    size_t *train_count,
    size_t *test_count
);
int predict_label(
    const IrisSample *train_samples,
    size_t train_count,
    const IrisSample *test_sample,
    int k
);
EvaluationResult evaluate_model(
    const IrisSample *train_samples,
    size_t train_count,
    const IrisSample *test_samples,
    size_t test_count,
    int k
);
const char *label_name(int label);

#endif
