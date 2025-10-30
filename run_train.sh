#!/usr/bin/env bash
source venv/bin/activate
python src/train.py --data_path data/insurance.csv --output_dir models/
