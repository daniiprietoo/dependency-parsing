# main.py (Refactored)
from conllu_reader import ConlluReader
from algorithm import ArcEager
from model import ParserMLP
from postprocessor import PostProcessor
from conll18_ud_eval import evaluate, load_conllu_file

def main():
    # 1. Config
    WORD_EMB_DIM = 300
    HIDDEN_DIM = 256
    EPOCHS = 20
    BATCH_SIZE = 256
    N_STACK_FEATS = 5
    N_BUFFER_FEATS = 5
    # 2. Load Data
    print("Loading data...")
    reader = ConlluReader()
    train_trees = reader.read_conllu_file(
        "data/en_partut-ud-train_clean.conllu", inference=False
    )
    dev_trees = reader.read_conllu_file(
        "data/en_partut-ud-dev_clean.conllu", inference=False
    )
    test_trees = reader.read_conllu_file(
        "data/en_partut-ud-test_clean.conllu", inference=True
    )

    # 3. Preprocess Data
    print("Preprocessing data...")
    train_trees = reader.remove_non_projective_trees(train_trees)
    dev_trees = reader.remove_non_projective_trees(dev_trees)
    print(f"Total training trees after cleaning: {len(train_trees)}")
    print(f"Total dev trees after cleaning: {len(dev_trees)}")

    # 4. Training Samples (Oracle)
    print("Generating training samples with oracle...")
    arc_eager = ArcEager()
    train_samples = [
        sample for tree in train_trees for sample in arc_eager.oracle(tree)
    ]
    dev_samples = [sample for tree in dev_trees for sample in arc_eager.oracle(tree)]
    print(f"Generated {len(train_samples)} training samples.")
    print(f"Generated {len(dev_samples)} dev samples.")


    # 6. Train Model
    print("Initializing model...")
    model = ParserMLP(
        word_emb_dim=WORD_EMB_DIM,
        hidden_dim=HIDDEN_DIM,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        nfeats=(N_STACK_FEATS, N_BUFFER_FEATS),
    )

    print("Training model...")
    model.train(train_samples, dev_samples)

    # 7. Evaluate on Dev Set
    print("Evaluating on dev set...")
    model.evaluate(dev_samples)

    # 8. Run Inference on Test Set
    print("Running inference on test set...")
    test_predictions = model.run(test_trees)
    reader.write_conllu_file("generated/test_output.conllu", test_predictions)

    # 9. Post-process and Final Evaluation
    print("Post-processing results...")
    postprocessor = PostProcessor()
    processed_trees = postprocessor.postprocess("generated/test_output.conllu")
    reader.write_conllu_file(
        "generated/test_output_postprocessed.conllu", processed_trees
    )

    print("Evaluating on test set...")
    gold_ud = load_conllu_file("data/en_partut-ud-test_clean.conllu")
    system_ud = load_conllu_file("generated/test_output_postprocessed.conllu")
    evaluation = evaluate(gold_ud, system_ud)

    print_evaluation(evaluation)


def print_evaluation(evaluation: dict[str, any]):
    print("\n" + "=" * 80)
    print("KEY METRICS:")
    print(f"  UAS: {100 * evaluation['UAS'].f1:.2f}%")
    print(f"  LAS: {100 * evaluation['LAS'].f1:.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
