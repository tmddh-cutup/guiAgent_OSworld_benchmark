#!/usr/bin/env bash

export GUI_AGENT_ROOT="D:/SeungO/gui_agent/guiAgent_OSworld_benchmark"
export OSWORLD_PROJECT_ROOT="D:/OSWorldHost/OSWorld"
export PYTHONPATH="$GUI_AGENT_ROOT;$OSWORLD_PROJECT_ROOT"


# VMware vmrun.exe 경로
export PATH="/c/Program Files (x86)/VMware/VMware Workstation:$PATH"

# VM 경로 및 snapshot 환경변수
export VMX="D:/OSWorldHost/OSWorld/vmware_vm_data/Ubuntu0/Ubuntu0.vmx"
export SNAPSHOT="init_state"

echo "[ENV] GUI_AGENT_ROOT=$GUI_AGENT_ROOT"
echo "[ENV] OSWORLD_PROJECT_ROOT=$OSWORLD_PROJECT_ROOT"
echo "[ENV] PYTHONPATH=$PYTHONPATH"
echo "[ENV] vmrun path check:"
which vmrun || true
