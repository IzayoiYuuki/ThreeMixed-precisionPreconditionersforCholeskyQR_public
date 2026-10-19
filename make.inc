CXX         = g++
NVCC        = nvcc
AR          = ar
RM          = rm
MKDIR       = mkdir

CPPFLAGS    =
NVCCFLAGS   = -O3 -std=c++17

ifeq ($(GETTIME),1)
CPPFLAGS  += -DGETTIME
NVCCFLAGS += -DGETTIME
endif

TARGET_LIB  = ./lib/libmpqr.a
