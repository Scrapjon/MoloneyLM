from moloneylm import *

# Main for now, would add one into moloneylm to call as a package (maybe?)

def main():

    tok = Tokenizer.construct_from_data(iterations=1000, n_jobs=16, chunk_size=20000)
    tok.save_grammar(Path(OUTPUT_DIR, "grammar.json"), n_jobs=16)
    tok.save_pairs(Path(OUTPUT_DIR, "pairs.json"))

    text = input("Write input here: ")

    predicted = run_predict(tok, text)
    print(predicted)

if __name__ == "__main__":
    main()