import subprocess
import multiprocessing

# Define all the commands you want to run
commands = [
    #"python run_simulated_annealing.py --csv-file Data/diff_score_sequences/60.csv --n-samples 55 --session-name qr_n-sample_55_cr_0.99_init_temp-1_seq_60 --cooling-rate 0.99 --score-threshold -60 --max-iterations 17250 --initial-temp 1.0",
    # "python run_simulated_annealing.py --csv-file Data/score_training_sequences.csv --n-samples 55 --session-name onehot_All_v2 \
    #       --cooling-rate 0.99 --score-threshold -40 --max-iterations 21525 --initial-temp 2.0 --embedding-type one_hot --plastic-type All",
    # "python run_simulated_annealing.py --csv-file Data/score_training_sequences.csv --n-samples 55 --session-name onehot_PET_only_v2 \
    #       --cooling-rate 0.99 --score-threshold -35 --max-iterations 21525 --initial-temp 2.0 --embedding-type one_hot --plastic-type PET_only",
    "python run_simulated_annealing.py --csv-file Data/PP.csv --n-samples 55 --session-name debug1 \
          --cooling-rate 0.99 --score-threshold -35 --max-iterations 21525 --initial-temp 2.0 --embedding-type one_hot --plastic-type PP-PET"
]

# Decide how many processes to run in parallel
num_processes = 1  # or however many cores you want to use

def run_command(cmd):
    """
    Helper function to run a single shell command using subprocess.
    """
    process = subprocess.Popen(cmd, shell=True)
    process.wait()

if __name__ == "__main__":
    with multiprocessing.Pool(processes=num_processes) as pool:
        pool.map(run_command, commands)