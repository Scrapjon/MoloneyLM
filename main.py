from moloneylm import *


# Main for now, would add one into moloneylm to call as a package (maybe?)

OUTPUT_DIR = Path("output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():

    #df = pd.read_csv("input/training_data.csv")

    #df = df.sample(100)

    #tok = Tokenizer.construct_from_data(iterations=1000, n_jobs=16, data=df["selftext"], subprocess=False)
    tok = Tokenizer()
    tok.load_pairs("output/pairs.json")
    # tok.save_grammar(Path(OUTPUT_DIR, "grammar.json"), n_jobs=16)
    # tok.save_pairs(Path(OUTPUT_DIR, "pairs.json"))

    text = input("Write input here: ")

    predicted = run_predict(tok, text)
    print(predicted)

if __name__ == "__main__":
    main()