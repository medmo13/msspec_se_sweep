memalloc_src               := memalloc/djprof_mod.f memalloc/dim_mod.f memalloc/modules.f memalloc/allocation.f 
cluster_gen_src            := $(wildcard cluster_gen/*.f)
common_sub_src             := $(wildcard common_sub/*.f)
renormalization_src        := $(wildcard renormalization/*.f)
phd_mi_noso_nosp_nosym_src := phd_mi_noso_nosp_nosym/ped_gpu_assembly_mod.f phd_mi_noso_nosp_nosym/ms_sweep_mf.f $(filter-out phd_mi_noso_nosp_nosym/lapack_axb.f phd_mi_noso_nosp_nosym/ped_gpu_assembly_mod.f phd_mi_noso_nosp_nosym/ms_sweep_mf.f, $(wildcard phd_mi_noso_nosp_nosym/*.f))

CUDA ?= 0
SWEEP_CUDA ?= 0
CUDA_BUILD = cpu
GPU_OBJECTS =
GPU_LINK_FLAGS =
ifeq ($(CUDA),1)
CUDA_BUILD = gpu
phd_mi_noso_nosp_nosym_src := $(filter-out phd_mi_noso_nosp_nosym/gpu_lu_stub.f, $(phd_mi_noso_nosp_nosym_src))
GPU_OBJECTS = $(BUILDDIR)/gpu/complex_lu.o $(BUILDDIR)/gpu/ped_assembly.o $(BUILDDIR)/gpu/ped_scatter.o
GPU_LINK_FLAGS = -lcusolver -lcudart -lcublas
GPU_CXX_LINK_FLAGS = -lstdc++
endif
ifeq ($(SWEEP_CUDA),1)
phd_mi_noso_nosp_nosym_src := $(filter-out phd_mi_noso_nosp_nosym/ms_sweep_gpu_stub.f, $(phd_mi_noso_nosp_nosym_src))
GPU_OBJECTS += $(BUILDDIR)/gpu/ms_sweep_gpu.o
SWEEP_NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
SWEEP_CUDA_ARCH ?= native
ifeq ($(dir $(SWEEP_NVCC)),/usr/bin/)
SWEEP_CUDA_LIBDIR ?= $(patsubst %/libcudart.so,%,$(firstword $(wildcard /usr/lib/x86_64-linux-gnu/libcudart.so /usr/local/cuda/lib64/libcudart.so)))
else
SWEEP_CUDA_LIBDIR ?= $(patsubst %/libcudart.so,%,$(firstword $(wildcard $(patsubst %/bin/,%/lib64/libcudart.so,$(dir $(SWEEP_NVCC))) /usr/local/cuda/lib64/libcudart.so /usr/lib/x86_64-linux-gnu/libcudart.so)))
endif
ifneq ($(strip $(SWEEP_CUDA_LIBDIR)),)
GPU_CXX_LINK_FLAGS += $(SWEEP_CUDA_LIBDIR)/libcudart.so -Wl,-rpath,$(SWEEP_CUDA_LIBDIR) -lstdc++
else
GPU_CXX_LINK_FLAGS += -lcudart -lstdc++
endif
endif

SRCS   = $(memalloc_src) $(cluster_gen_src) $(common_sub_src) $(renormalization_src) $(phd_mi_noso_nosp_nosym_src)
MAIN_F = phd_mi_noso_nosp_nosym/main.f
SO     = _phd_mi_noso_nosp_nosym.so

include ../../../options.mk

$(BUILDDIR)/gpu/ms_sweep_gpu.o: gpu/ms_sweep_gpu.cu
	mkdir -p $(dir $@)
	$(SWEEP_NVCC) -ccbin $(NVCC_CCBIN) -std=c++17 -O3 -arch=$(SWEEP_CUDA_ARCH) -Xcompiler=-fPIC -c $< -o $@

$(BUILDDIR)/phd_mi_noso_nosp_nosym/gpu_lu_stub.o: $(BUILDDIR)/phd_mi_noso_nosp_nosym/ped_gpu_assembly_mod.o
$(BUILDDIR)/phd_mi_noso_nosp_nosym/axb_mat_ms_la.o: $(BUILDDIR)/phd_mi_noso_nosp_nosym/ped_gpu_assembly_mod.o $(BUILDDIR)/phd_mi_noso_nosp_nosym/ms_sweep_mf.o
