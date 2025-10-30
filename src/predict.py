import joblib
import pandas as pd
import argparse
import json

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--input_json', required=True)
    return parser.parse_args()

def main():
    args = parse_args()
    model = joblib.load(args.model_path)
    inp = json.loads(open(args.input_json).read())
    df = pd.DataFrame([inp])
    pred = model.predict(df)
    print(float(pred[0]))

if __name__ == '__main__':
    main()
