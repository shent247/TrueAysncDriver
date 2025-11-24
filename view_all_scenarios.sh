RESULT_DIR="/mnt/data/AsyncDriver/simulation_results/simulation/asyncdriver_true_async_0.5s"
PORT=${1:-5007}

PATHS=""
count=0

echo "Scanning for simulation results..."
for sim_dir in $(find ${RESULT_DIR} -type d -name "2025.*" | sort); do
    if [ -f "${sim_dir}/nuboard_*.nuboard" ] || [ -d "${sim_dir}/simulation_log" ]; then
        echo "   Found: ${sim_dir}"
        if [ -z "$PATHS" ]; then
            PATHS="\"${sim_dir}\""
        else
            PATHS="${PATHS},\"${sim_dir}\""
        fi
        count=$((count+1))
    fi
done

CMD="python -m nuplan.planning.script.run_nuboard simulation_path=[${PATHS}] +port=${PORT}"

eval ${CMD}
