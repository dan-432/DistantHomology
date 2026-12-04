import HMM

if __name__ == "__main__":
    # Create a simple HMM with 2 states and 3 observation symbols
    file = "data/fragmented_fmn/both_cluster_cms.cm"

    print(f"Parsing HMM file: {file}")

    hmms = HMM.parse_HMM_file(file)

    print(f"Parsed {len(hmms)} HMMs from file.")

    for hmm in hmms:
        for i in range(3):
            print(f"Emitting sequence {i + 1} for HMM: {hmm.name}")
            print(f"Emitted sequence: {hmm.emit_sequence()}")
            print()
        print()