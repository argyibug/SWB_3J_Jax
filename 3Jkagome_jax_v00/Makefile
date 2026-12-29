# ============================================================
# Makefile for 27-site 3J Kagome SWB / SBMFT (JAX)
# 用法: make help
# 前台运行示例: make single / make scan1d / make scan2d
# 后台 nohup 示例: make nohup-scan2d NP=10 L1=4
# 日志、PID 与完整命令写入 LOG_DIR (默认 ./logs/)
# ============================================================
SHELL := /bin/bash
.DEFAULT_GOAL := help

# 无缓冲输出，便于 nohup 实时查看日志；服务器无显示时使用 Agg
PYTHONUNBUFFERED ?= 1
MPLBACKEND ?= Agg
export PYTHONUNBUFFERED MPLBACKEND

# ---------------- 路径与并行 ----------------
ROOT ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
LOG_DIR ?= $(ROOT)/logs
ifndef STAMP
  STAMP := $(shell date +%Y%m%d_%H%M%S)
endif

# ---------------- 运行环境 (本地 / blackbody) ----------------
# SWB_SITE=auto 时按主机名自动选择：blackbody*/bh*/cn* 视为 blackbody，其余视为 local。
# 也可显式指定 SWB_SITE=local 或 SWB_SITE=blackbody。
SWB_SITE ?= auto
ifeq ($(SWB_SITE),auto)
  ifneq (,$(filter blackbody% bh% cn%,$(shell hostname -s 2>/dev/null)))
    SWB_SITE := blackbody
  else
    SWB_SITE := local
  endif
endif
ifeq ($(SWB_SITE),blackbody)
  PYTHON ?= python3
  MPIEXEC ?= mpiexec
  PYTHON_MODULE ?= python/3.13_GPU
else ifeq ($(SWB_SITE),local)
  PYTHON ?= /home/argyibug/anaconda3/bin/python
  MPIEXEC ?= /home/argyibug/anaconda3/bin/mpiexec
  PYTHON_MODULE ?=
else
  $(error SWB_SITE 必须是 auto/local/blackbody，当前为 '$(SWB_SITE)')
endif

# PYTHON_MODULE 非空时，前后台命令及 sbatch 脚本都会先 source /etc/profile 再 module load。
ENV_LOAD = $(if $(strip $(PYTHON_MODULE)),source /etc/profile >/dev/null 2>&1; module load $(PYTHON_MODULE) || exit 1;,)

SBATCH ?= sbatch
NP ?= 10
SWB_SCRIPT ?= run_swb_calculation_jax.py
SPECTRA_SCRIPT ?= run_spectra_calculation_jax.py

# ---------------- 物理与求解参数 ----------------
L1 ?= 4
J1 ?= 1.0
J2 ?= 0.4
Jh ?= 1.0
S ?= 0.5
MODE ?= zero_temp
BETA ?= 100.0
ANSATZ ?= auto
MIXING ?= 0.5
ANDERSON ?= 5
TOL ?= 1e-7
MAX_ITER ?= 200
DEVICE ?= auto
SAVE_BOND_PLOT ?= 0
N_QUAD ?= 24

# ---------------- 1D / 2D 扫描参数 ----------------
SCAN_PARAM ?= J2
SCAN_VALUES ?= 0.2,0.4,0.6,0.8,0.9,1.0
SCAN_J1 ?= 0.6,0.8,1.0
SCAN_J2 ?= 0.2,0.4,0.6,0.8
RESUME ?= 0
ENERGY_1OVERN ?= 0

# ---------------- 光谱参数 ----------------
SPECTRA_PATH ?= H0
H_FIELD ?= -1
N_K ?= 20
ETA ?= 0.03
DOMEGA ?= 0.02
MAX_OMEGA ?= 2.5
BATCH_SIZE ?= 80
STATIC_2D ?= 0

# ---------------- Slurm 分区预设 (沿用 makefile_QMC 中注释的服务器选项) ----------------
# 仅用于 sbatch-* 目标；nohup-* 目标不经过 Slurm，仍在当前节点直接 mpirun 后台运行。
# makefile_QMC 原注释:
#   #sbatch -N 1 -n 64 --partition="amd" --qos="long" --constraint="CPU_SKU:7842" --time=7-
#   #sbatch -N 1 -n 32 --partition="pluto,charon,neptune"
#   #sbatch -N 10 -p th_mt_long
#   #sbatch -N 1 -n 1 -p th_mt
#   #sbatch -N 1 -n 1 -p th_ft
# SLURM_PRESET 可取 none / amd / pluto / th_mt_long / th_mt / th_ft；
# 也可单独覆盖 SLURM_PARTITION / SLURM_QOS / SLURM_CONSTRAINT / SLURM_TIME / SLURM_NODES / SLURM_NTASKS。
SLURM_PRESET ?= none
ifeq ($(SLURM_PRESET),amd)
  SLURM_NODES ?= 1
  SLURM_PARTITION ?= amd
  SLURM_QOS ?= long
  SLURM_CONSTRAINT ?= CPU_SKU:7842
  SLURM_TIME ?= 7-
else ifeq ($(SLURM_PRESET),pluto)
  SLURM_NODES ?= 1
  SLURM_PARTITION ?= pluto,charon,neptune
else ifeq ($(SLURM_PRESET),th_mt_long)
  SLURM_NODES ?= 10
  SLURM_PARTITION ?= th_mt_long
else ifeq ($(SLURM_PRESET),th_mt)
  SLURM_NODES ?= 1
  SLURM_PARTITION ?= th_mt
else ifeq ($(SLURM_PRESET),th_ft)
  SLURM_NODES ?= 1
  SLURM_PARTITION ?= th_ft
else ifneq ($(SLURM_PRESET),none)
  $(error SLURM_PRESET 必须是 none/amd/pluto/th_mt_long/th_mt/th_ft，当前为 '$(SLURM_PRESET)')
endif
SLURM_NODES ?= 1
SLURM_NTASKS ?= $(NP)
SLURM_PARTITION ?=
SLURM_QOS ?=
SLURM_CONSTRAINT ?=
SLURM_TIME ?=
SLURM_EXTRA ?=

# ---------------- 相图绘制参数 ----------------
PHASE_BETA_SUFFIX = $(if $(filter finite_temp,$(MODE)),_beta$(shell printf '%g' $(BETA)),)
PHASE_NPZ ?= results/phase_scan2d_Jh$(shell printf '%g' $(Jh))_S$(shell printf '%g' $(S))_L$(L1)$(PHASE_BETA_SUFFIX).npz
TIE_TOL ?= 1e-5
NO_ANNOTATE ?= 0

ifneq ($(filter $(SCAN_PARAM),J1 J2),$(SCAN_PARAM))
$(error SCAN_PARAM 必须是 J1 或 J2，当前为 '$(SCAN_PARAM)')
endif
ifneq (,$(filter 0 -%,$(NP)))
$(error NP 必须是正整数，当前为 '$(NP)')
endif

# ---------------- 命令定义 ----------------
SWB_BASE_FLAGS = --L1 $(L1) --Jh $(Jh) --S $(S) --mode $(MODE) --beta $(BETA) \
	--ansatz $(ANSATZ) --mixing $(MIXING) --anderson $(ANDERSON) --tol $(TOL) \
	--max_iter $(MAX_ITER) --device $(DEVICE)

SWB_SINGLE_CMD = $(PYTHON) $(SWB_SCRIPT) --J1 $(J1) --J2 $(J2) $(SWB_BASE_FLAGS) $(if $(filter 1,$(SAVE_BOND_PLOT)),--save_bond_plot,)
SWB_ENERGY_CMD = $(SWB_SINGLE_CMD) --energy_1overN --n_quad $(N_QUAD)

# NP > 1 时自动使用 mpiexec -n NP 运行扫描；NP=1 时为串行
SWB_MPI_PREFIX = $(if $(filter-out 1,$(NP)),$(MPIEXEC) -n $(NP),)
SWB_SCAN_RESUME = $(if $(filter 1,$(RESUME)),--resume,)
SWB_SCAN_1OVERN = $(if $(filter 1,$(ENERGY_1OVERN)),--energy_1overN --n_quad $(N_QUAD),)
SWB_SCAN_BASE = $(SWB_MPI_PREFIX) $(PYTHON) $(SWB_SCRIPT)
SWB_SCAN1D_CMD = $(SWB_SCAN_BASE) --J1 $(J1) --J2 $(J2) $(SWB_BASE_FLAGS) $(SWB_SCAN_RESUME) $(SWB_SCAN_1OVERN) --scan_$(SCAN_PARAM) '$(SCAN_VALUES)'
SWB_SCAN2D_CMD = $(SWB_SCAN_BASE) $(SWB_BASE_FLAGS) $(SWB_SCAN_RESUME) $(SWB_SCAN_1OVERN) --scan_J1 '$(SCAN_J1)' --scan_J2 '$(SCAN_J2)'

SPECTRA_BASE_FLAGS = --L1 $(L1) --J1 $(J1) --J2 $(J2) --Jh $(Jh) --S $(S) \
	--mode $(MODE) --beta $(BETA) --h_field $(H_FIELD) --path $(SPECTRA_PATH) \
	--n_k $(N_K) --eta $(ETA) --domega $(DOMEGA) --max_omega $(MAX_OMEGA) \
	--batch_size $(BATCH_SIZE) --device $(DEVICE)
SPECTRA_CMD = $(PYTHON) $(SPECTRA_SCRIPT) $(SPECTRA_BASE_FLAGS) $(if $(filter 1,$(STATIC_2D)),--static_2d,)

# 后台 nohup 启动宏: $(call RUN_NOHUP,<tag>,<command>)
define RUN_NOHUP
	@mkdir -p "$(LOG_DIR)"
	@log="$(LOG_DIR)/$(1)_$(STAMP).log"; pid="$${log%.log}.pid"; cmd="$${log%.log}.cmd"; \
	printf '%s\n' "$(2)" > "$$cmd"; \
	( cd "$(ROOT)" || exit 1; \
	  $(ENV_LOAD) \
	  nohup $(2) > "$$log" 2>&1 < /dev/null & \
	  echo $$! > "$$pid" ) || exit 1; \
	echo "[$(1)] started in background"; \
	echo "  PID : $$(cat "$$pid")"; \
	echo "  LOG : $$log"; \
	echo "  CMD : $$cmd"; \
	echo "  tail: tail -f $$log"
endef

# Slurm 提交宏: $(call SUBMIT_SLURM,<tag>,<command>)
define SUBMIT_SLURM
	@mkdir -p "$(LOG_DIR)"
	@script="$(LOG_DIR)/$(1)_$(STAMP).sbatch"; log="$(LOG_DIR)/$(1)_$(STAMP).slurm.log"; \
	{ \
	  echo '#!/bin/bash'; \
	  echo '#SBATCH --job-name=swb-$(1)'; \
	  echo "#SBATCH --output=$$log"; \
	  echo "#SBATCH --error=$$log"; \
	  [ -n "$(SLURM_NODES)" ] && echo "#SBATCH --nodes=$(SLURM_NODES)"; \
	  [ -n "$(SLURM_NTASKS)" ] && echo "#SBATCH --ntasks=$(SLURM_NTASKS)"; \
	  [ -n "$(SLURM_PARTITION)" ] && echo "#SBATCH --partition=$(SLURM_PARTITION)"; \
	  [ -n "$(SLURM_QOS)" ] && echo "#SBATCH --qos=$(SLURM_QOS)"; \
	  [ -n "$(SLURM_CONSTRAINT)" ] && echo "#SBATCH --constraint=$(SLURM_CONSTRAINT)"; \
	  [ -n "$(SLURM_TIME)" ] && echo "#SBATCH --time=$(SLURM_TIME)"; \
	  [ -n "$(SLURM_EXTRA)" ] && echo "#SBATCH $(SLURM_EXTRA)"; \
	  echo ''; \
	  echo 'export PYTHONUNBUFFERED=1'; \
	  echo 'export MPLBACKEND=Agg'; \
	  echo 'cd "$(ROOT)" || exit 1'; \
	  if [ -n "$(PYTHON_MODULE)" ]; then \
	    echo 'source /etc/profile >/dev/null 2>&1'; \
	    echo 'module load $(PYTHON_MODULE) || exit 1'; \
	  fi; \
	  printf '%s\n' "$(2)"; \
	} > "$$script"; \
	echo "[$(1)] sbatch script: $$script"; \
	echo "  log: $$log"; \
	$(SBATCH) "$$script"
endef

# ---------------- 前台目标 ----------------
single:
	@cd "$(ROOT)" || exit 1; $(ENV_LOAD) $(SWB_SINGLE_CMD)

scan1d:
	@cd "$(ROOT)" || exit 1; $(ENV_LOAD) $(SWB_SCAN1D_CMD)

scan2d:
	@cd "$(ROOT)" || exit 1; $(ENV_LOAD) $(SWB_SCAN2D_CMD)

energy1overN:
	@cd "$(ROOT)" || exit 1; $(ENV_LOAD) $(SWB_ENERGY_CMD)

spectra:
	@cd "$(ROOT)" || exit 1; $(ENV_LOAD) $(SPECTRA_CMD)

gaussian108: MODE := gaussian_108
gaussian108:
	@cd "$(ROOT)" || exit 1; $(ENV_LOAD) $(SPECTRA_CMD)

# ---------------- nohup 后台目标 ----------------
nohup-single:
	$(call RUN_NOHUP,single,$(SWB_SINGLE_CMD))

nohup-scan1d:
	$(call RUN_NOHUP,scan1d,$(SWB_SCAN1D_CMD))

nohup-scan2d:
	$(call RUN_NOHUP,scan2d,$(SWB_SCAN2D_CMD))

nohup-energy1overN:
	$(call RUN_NOHUP,energy1overN,$(SWB_ENERGY_CMD))

nohup-spectra:
	$(call RUN_NOHUP,spectra,$(SPECTRA_CMD))

nohup-gaussian108: MODE := gaussian_108
nohup-gaussian108:
	$(call RUN_NOHUP,gaussian108,$(SPECTRA_CMD))

# ---------------- Slurm 提交目标 ----------------
sbatch-scan1d:
	$(call SUBMIT_SLURM,scan1d,$(SWB_SCAN1D_CMD))

sbatch-scan2d:
	$(call SUBMIT_SLURM,scan2d,$(SWB_SCAN2D_CMD))

# ---------------- 后处理与检查 ----------------
phase-diagram:
	@cd "$(ROOT)" || exit 1; $(ENV_LOAD) $(PYTHON) plot_phase_diagram.py "$(PHASE_NPZ)" --tie-tol $(TIE_TOL) $(if $(filter 1,$(NO_ANNOTATE)),--no-annotate,)

show-config:
	@echo "ROOT      = $(ROOT)"
	@echo "LOG_DIR   = $(LOG_DIR)"
	@echo "SWB_SITE  = $(SWB_SITE)"
	@echo "MODULE    = $(if $(PYTHON_MODULE),$(PYTHON_MODULE),(none))"
	@echo "PYTHON    = $(PYTHON)"
	@echo "MPIEXEC   = $(MPIEXEC)  NP=$(NP)"
	@echo "single    : $(SWB_SINGLE_CMD)"
	@echo "scan1d    : $(SWB_SCAN1D_CMD)"
	@echo "scan2d    : $(SWB_SCAN2D_CMD)"
	@echo "energy1/N : $(SWB_ENERGY_CMD)"
	@echo "spectra   : $(SPECTRA_CMD)"

status:
	@echo "== Running SWB / spectra processes =="
	@pgrep -af '[r]un_swb_calculation_jax.py|[r]un_spectra_calculation_jax.py' || echo "  (none)"
	@echo "== Latest logs in $(LOG_DIR) =="
	@ls -lt "$(LOG_DIR)"/*.log 2>/dev/null | head -10 || true

help:
	@echo "============================================================"
	@echo "27-site 3J Kagome SWB Makefile"
	@echo "============================================================"
	@echo "核心目标:"
	@echo "  make single                         单点鞍点求解 (前台)"
	@echo "  make scan1d SCAN_PARAM=J2 SCAN_VALUES=0.2,0.4,0.6  1D 扫描"
	@echo "  make scan2d SCAN_J1=0.6,0.8,1.0 SCAN_J2=0.2,0.4,0.6  2D 扫描"
	@echo "  make energy1overN                   单点 + 216 键模 1/N 修正"
	@echo "  make spectra                        色散与动力学结构因子"
	@echo "  make gaussian108                    108x108 对称破缺 243 场 RPA 谱"
	@echo "  make phase-diagram                  绘制 2D 相图 (PHASE_NPZ=...)"
	@echo "  make show-config                    显示本次展开后的完整命令"
	@echo "  make status                         查看运行中的任务与最近日志"
	@echo ""
	@echo "nohup 后台目标 (输出写入 $(LOG_DIR)):"
	@echo "  make nohup-single | nohup-scan1d | nohup-scan2d"
	@echo "  make nohup-energy1overN | nohup-spectra | nohup-gaussian108"
	@echo ""
	@echo "Slurm 提交 (保留 makefile_QMC 中的分区预设，提交前可先用 SBATCH=... 测试):"
	@echo "  make sbatch-scan1d SLURM_PRESET=amd NP=64        # amd + long + CPU_SKU:7842 + time=7-"
	@echo "  make sbatch-scan2d SLURM_PRESET=pluto NP=32      # pluto,charon,neptune"
	@echo "  make sbatch-scan2d SLURM_PRESET=th_mt_long        # th_mt_long (-N 10)"
	@echo "  SLURM_PRESET 也可取 th_mt / th_ft；或直接覆盖 SLURM_PARTITION 等变量"
	@echo "  nohup 扫描默认 NP=10 个 MPI rank；每个 rank 的 BLAS/XLA 线程在 MPI 模式下为 1"
	@echo ""
	@echo "运行环境 (SWB_SITE=auto/local/blackbody):"
	@echo "  blackbody 自动使用 PYTHON=python3、MPIEXEC=mpiexec、MODULE=python/3.13_GPU；"
	@echo "  前台、nohup 和 sbatch 脚本均会自动 source /etc/profile 并 module load。"
	@echo "  扫描范围格式: 逗号列表 或 start:stop:num (num 为点数)；例如 0.1:1.0:91 = 0.1..1.0 step 0.01"
	@echo "示例:"
	@echo "  make nohup-scan2d NP=10 L1=4 SCAN_J1=0.6,0.8,1.0 SCAN_J2=0.2,0.4,0.6,0.8"
	@echo "  后台启动后会打印日志路径；用 tail -f 日志 查看进度"
	@echo ""
	@echo "当前参数:"
	@echo "  SWB_SITE=$(SWB_SITE)  MODULE=$(if $(PYTHON_MODULE),$(PYTHON_MODULE),(none))"
	@echo "  PYTHON=$(PYTHON)  MPIEXEC=$(MPIEXEC)  NP=$(NP)"
	@echo "  L1=$(L1) J1=$(J1) J2=$(J2) Jh=$(Jh) S=$(S) MODE=$(MODE) BETA=$(BETA)"
	@echo "  ANSATZ=$(ANSATZ) MIXING=$(MIXING) ANDERSON=$(ANDERSON) TOL=$(TOL) MAX_ITER=$(MAX_ITER) DEVICE=$(DEVICE)"
	@echo "  SCAN_PARAM=$(SCAN_PARAM) SCAN_VALUES=$(SCAN_VALUES) RESUME=$(RESUME) ENERGY_1OVERN=$(ENERGY_1OVERN) N_QUAD=$(N_QUAD)"
	@echo "  SCAN_J1=$(SCAN_J1) SCAN_J2=$(SCAN_J2)"
	@echo "  SPECTRA_PATH=$(SPECTRA_PATH) H_FIELD=$(H_FIELD) N_K=$(N_K) ETA=$(ETA) STATIC_2D=$(STATIC_2D)"
	@echo "  SLURM_PRESET=$(SLURM_PRESET) PARTITION=$(SLURM_PARTITION) NTASKS=$(SLURM_NTASKS) NODES=$(SLURM_NODES)"
	@echo ""
	@echo "提示: 任何变量都可用 make 目标 变量=值 覆盖 (如 NP=1 关闭 MPI)"

# ---------------- makefile_QMC 风格的大写别名 ----------------
Single: single
Scan1D: scan1d
Scan2D: scan2d
NohupSingle: nohup-single
NohupScan1D: nohup-scan1d
NohupScan2D: nohup-scan2d
Energy1overN: energy1overN
Spectra: spectra
Gaussian108: gaussian108

.PHONY: help single scan1d scan2d energy1overN spectra gaussian108 \
	nohup-single nohup-scan1d nohup-scan2d nohup-energy1overN nohup-spectra nohup-gaussian108 \
	sbatch-scan1d sbatch-scan2d \
	phase-diagram show-config status \
	Single Scan1D Scan2D NohupSingle NohupScan1D NohupScan2D Energy1overN Spectra Gaussian108
