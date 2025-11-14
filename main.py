from conllu_reader import ConlluReader
from algorithm import ArcEager
from model import ParserMLP
from postprocessor import PostProcessor
from conll18_ud_eval import evaluate, load_conllu_file

def read_file(reader, path, inference):
    trees = reader.read_conllu_file(path, inference)
    print(f"Read a total of {len(trees)} sentences from {path}")
    print (f"Printing the first sentence of the training set... trees[0] = {trees[0]}")
    for token in trees[0]:
        print (token)
    print ()
    return trees


"""
ALREADY IMPLEMENTED
Read and convert CoNLLU files into tree structures
"""
# Initialize the ConlluReader
reader = ConlluReader()
train_trees = read_file(reader,path="data/en_partut-ud-train_clean.conllu", inference=False)
dev_trees = read_file(reader,path="data/en_partut-ud-dev_clean.conllu", inference=False)
test_trees = read_file(reader,path="data/en_partut-ud-test_clean.conllu", inference=True)

"""
We remove the non-projective sentences from the training and development set,
as the Arc-Eager algorithm cannot parse non-projective sentences.

We don't remove them from test set set, because for those we only will do inference
"""
train_trees = reader.remove_non_projective_trees(train_trees)
dev_trees = reader.remove_non_projective_trees(dev_trees)

print ("Total training trees after removing non-projective sentences", len(train_trees))
print ("Total dev trees after removing non-projective sentences", len(dev_trees))
print ("Total test trees", len(test_trees))
# Create and instance of the ArcEager
arc_eager = ArcEager()

print ("\n ------ TODO: Implement the rest of the assignment ------")

# TODO: Complete the ArcEager algorithm class.
# 1. Implement the 'oracle' function and auxiliary functions to determine the correct parser actions.
#    Note: The SHIFT action is already implemented as an example.
#    Additional Note: The 'create_initial_state()', 'final_state()', and 'gold_arcs()' functions are already implemented.
# 2. Use the 'oracle' function in ArcEager to generate all training samples, creating a dataset for training the neural model.
# 3. Utilize the same 'oracle' function to generate development samples for model tuning and evaluation.
# Generate training samples
train_samples = []
for tree in train_trees:
    samples = arc_eager.oracle(tree)
    train_samples.extend(samples)

# Generate dev samples
dev_samples = []
for tree in dev_trees:
    samples = arc_eager.oracle(tree)
    dev_samples.extend(samples)

print(f"Generated {len(train_samples)} training samples")
print(train_samples[0])
print(f"Generated {len(dev_samples)} dev samples")
print(dev_samples[0])

# TODO: Implement the 'state_to_feats' function in the Sample class.
# This function should convert the current parser state into a list of features for use by the neural model classifier.

# TODO: Define and implement the neural model in the 'model.py' module.
# 1. Train the model on the generated training dataset.
# 2. Evaluate the model's performance using the development dataset.
# 3. Conduct inference on the test set with the trained model.
# 4. Save the parsing results of the test set in CoNLLU format for further analysis.

model = ParserMLP(
    word_emb_dim=50,
    hidden_dim=200,
    epochs=10,
    batch_size=64,
)

model.train(train_samples, dev_samples)

model.evaluate(dev_samples)

test_predictions = model.run(test_trees)

# DEBUG: Print first sentence to verify format
print("\n=== DEBUG: First predicted sentence ===")
for token in test_predictions[0]:
    print(f"{token.id}\t{token.form}\thead={token.head}\tdeprel={token.deprel}")
print("=======================================\n")


reader.write_conllu_file("generated/test_output.conllu", test_predictions)

postprocessor = PostProcessor()

processed_trees = postprocessor.postprocess("generated/test_output.conllu")

reader.write_conllu_file("generated/test_output_postprocessed.conllu", processed_trees)

gold_ud = load_conllu_file("data/en_partut-ud-test_clean.conllu")
system_ud = load_conllu_file("generated/test_output_postprocessed.conllu")

evaluation = evaluate(gold_ud, system_ud)
print("Evaluation Results after Post-processing:")

# Print results
print("Metric     | Precision |    Recall |  F1 Score | AligndAcc")
print("-----------+-----------+-----------+-----------+-----------")
for metric in [
    "Tokens",
    "Sentences",
    "Words",
    "UPOS",
    "XPOS",
    "UFeats",
    "AllTags",
    "Lemmas",
    "UAS",
    "LAS",
    "CLAS",
    "MLAS",
    "BLEX",
]:
    print(
        "{:11}|{:10.2f} |{:10.2f} |{:10.2f} |{}".format(
            metric,
            100 * evaluation[metric].precision,
            100 * evaluation[metric].recall,
            100 * evaluation[metric].f1,
            (
                "{:10.2f}".format(100 * evaluation[metric].aligned_accuracy)
                if evaluation[metric].aligned_accuracy is not None
                else ""
            ),
        )
    )

print("\n" + "=" * 80)
print("KEY METRICS:")
print(f"  UAS (Unlabeled Attachment Score): {100 * evaluation['UAS'].f1:.2f}%")
print(f"  LAS (Labeled Attachment Score):   {100 * evaluation['LAS'].f1:.2f}%")
print(f"  MLAS Score:                        {100 * evaluation['MLAS'].f1:.2f}%")
print(f"  BLEX Score:                        {100 * evaluation['BLEX'].f1:.2f}%")
print("=" * 80)

# TODO: Utilize the 'postprocessor' module (already implemented).
# 1. Read the output saved in the CoNLLU file and address any issues with ill-formed trees.
# 2. Specify the file path: path = "<YOUR_PATH_TO_OUTPUT_FILE>"
# 3. Process the file: trees = postprocessor.postprocess(path)
# 4. Save the processed trees to a new output file.
