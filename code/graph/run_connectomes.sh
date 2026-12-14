#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --account=def-grova_cpu
#SBATCH --job-name=connectomes

###########################
# CONFIG (EDIT THESE ONLY)
###########################

# SPARK tseries for all subjects
export TseriesGlob="/lustre06/project/6002437/mahdi199/tseries/*/tseries.mat"

# Composite atlas: each parcel is a node (no merging in code)
export CompositeAtlas="/lustre06/project/6002437/mahdi199/SPARK_python/development/parcel/Composite_Schaefer100_TianS1_MNI152_2mm_ThalMerged.nii.gz"
export LabelsTSV="/lustre06/project/6002437/mahdi199/SPARK_python/development/parcel/Composite_Schaefer100_TianS1_MNI152_2mm_ThalMerged_labels_with_networks.tsv"

# SPARK mask (currently loaded but not used in computations)
export MaskPath="/lustre06/project/6002437/mahdi199/SPARK_python/mask/GM_minus_CSF_thr10.nii"

# Output directory (fast scratch!)
export OutDir="/lustre06/project/6002437/mahdi199/SPARK_python/development/Graph/GRAPH_connectomes-full"

# Fisher-z transform for *per-subject* matrices? (True/False)
# - False  → store per-subject W as raw r, but group average is still done in z-space.
# - True   → store per-subject W in z; group average also in z.
export FisherZ="False"

# Minimum number of voxels for each node
export MinVox="5"

# Overwrite existing per-subject results? (True/False)
export Overwrite="True"


##########################################
# Environment setup
##########################################

module load StdEnv/2023 python/3.10.13 scipy-stack/2023b
source /lustre06/project/6002437/mahdi199/spark_env_py/bin/activate

##########################################
# Run Python code
##########################################

python /lustre06/project/6002437/mahdi199/SPARK_python/development/Graph/Graph_connectomes.py
