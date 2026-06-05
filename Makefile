CC = gcc
CFLAGS = -std=c11 -Wall -Wextra -O2 -Iinclude
TARGET = flower_classify
SOURCES = src/main.c src/iris_knn.c

ifeq ($(OS),Windows_NT)
TARGET := $(TARGET).exe
RM = del /Q
else
RM = rm -f
endif

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SOURCES) include/iris_knn.h
	$(CC) $(CFLAGS) -o $(TARGET) $(SOURCES) -lm

run: $(TARGET)
	./$(TARGET)

clean:
	$(RM) $(TARGET)
