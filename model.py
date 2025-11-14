from pyexpat import features
from conllu_token import Token
from algorithm import Sample, State, Transition
from algorithm import ArcEager
import numpy as np
from keras import layers, Model
from keras.callbacks import EarlyStopping


class ParserMLP:
    """
    A Multi-Layer Perceptron (MLP) class for a dependency parser, using TensorFlow and Keras.

    This class implements a neural network model designed to predict transitions in a dependency
    parser. It utilizes the Keras Functional API, which is more suited for multi-task learning scenarios
    like this one. The network is trained to map parsing states to transition actions, facilitating
    the parsing process in natural language processing tasks.

    Attributes:
        word_emb_dim (int): Dimensionality of the word embeddings. Defaults to 100.
        hidden_dim (int): Dimension of the hidden layer in the neural network. Defaults to 64.
        epochs (int): Number of training epochs. Defaults to 1.
        batch_size (int): Size of the batches used in training. Defaults to 64.

    Methods:
        train(training_samples, dev_samples): Trains the MLP model using the provided training and
            development samples. It maps these samples to IDs that can be processed by an embedding
            layer and then calls the Keras compile and fit functions.

        evaluate(samples): Evaluates the performance of the model on a given set of samples. The
            method aims to assess the accuracy in predicting both the transition and dependency types,
            with expected accuracies ranging between 75% and 85%.

        run(sents): Processes a list of sentences (tokens) using the trained model to perform dependency
            parsing. This method implements the vertical processing of sentences to predict parser
            transitions for each token.

        Feel free to add other parameters and functions you might need to create your model
    """

    def __init__(
        self,
        word_emb_dim: int = 100,
        hidden_dim: int = 64,
        epochs: int = 1,
        batch_size: int = 64,
    ):
        """
        Initializes the ParserMLP class with the specified dimensions and training parameters.

        Parameters:
            word_emb_dim (int): The dimensionality of the word embeddings.
            hidden_dim (int): The size of the hidden layer in the MLP.
            epochs (int): The number of epochs for training the model.
            batch_size (int): The batch size used during model training.
        """
        self.word_emb_dim = word_emb_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size

        self.word_vectorizer = layers.TextVectorization(
            max_tokens=10000, output_mode="int", standardize=None, split=None
        )

        self.pos2id = {"<PAD>": 0, "<UNK>": 1}
        self.id2pos = {0: "<PAD>", 1: "<UNK>"}
        self.action2id = {}
        self.dep2id = {"<NONE>": 0}  # shift and reduce do not have deps
        self.id2action = {}
        self.id2dep = {0: "<NONE>"}

        self.model: Model
        self.arc_eager = ArcEager()

    def _build_vocabularies(self, samples: list["Sample"], nfeats: int = 8):
        """
        Builds the necessary vocabularies for words, POS tags, transitions, and dependency types.

        Uses the TextVectorization layer from Keras for words and manual dictionaries for POS tags,
        actions, and dependencies.

        Parameters:
            samples (list[Sample]): A list of samples used to build the vocabularies.
        """
        words = []
        pos_tags = []
        actions = []
        deps = []

        n_feats_idx = nfeats // 2  # Number of features expected from state_to_feats

        for sample in samples:
            feats = sample.state_to_feats(nbuffer_feats=2, nstack_feats=2)
            words.extend(feats[:n_feats_idx])
            pos_tags.extend(feats[n_feats_idx:])
            actions.append(sample.transition.action)
            if sample.transition.dependency is not None:
                deps.append(sample.transition.dependency)

        self.word_vectorizer.adapt(words)

        # Tag vocabulary
        for tag in set(pos_tags):
            if tag not in self.pos2id:
                pos_idx = len(self.pos2id)
                self.pos2id[tag] = pos_idx
                self.id2pos[pos_idx] = tag

        for action in set(actions):
            if action not in self.action2id:
                action_idx = len(self.action2id)
                self.action2id[action] = action_idx
                self.id2action[action_idx] = action

        for dep in set(deps):
            if dep not in self.dep2id:
                dep_idx = len(self.dep2id)
                self.dep2id[dep] = dep_idx
                self.id2dep[dep_idx] = dep

        print(
            f"Vocab sizes - Words: {self.word_vectorizer.vocabulary_size()}, "
            f"POS: {len(self.pos2id)}, Actions: {len(self.action2id)}, Deps: {len(self.dep2id)}"
        )

    def _samples_to_arrays(self, samples: list["Sample"], nfeats: int = 8):
        """
        Transforms a list of samples into numpy arrays suitable for model training.

        Parameters:
            samples (list[Sample]): A list of samples to be converted.
            nfeats (int): The number of features to extract from each sample's state.
        Returns:
            Tuple of numpy arrays: (X_words, X_pos, Y_act, Y_deps)
        """

        vocab = self.word_vectorizer.get_vocabulary()
        word2id = {word: idx for idx, word in enumerate(vocab)}

        print([str(sample) for sample in samples[0:4]])
        X_words = []
        X_pos = []
        Y_act = []
        Y_deps = []
        n_feats_idx = nfeats // 2
        sample_weight_dep = np.zeros(len(samples), dtype=np.float32)

        for i, sample in enumerate(samples):
            feats = sample.state_to_feats(nbuffer_feats=2, nstack_feats=2)

            words = feats[:n_feats_idx]
            words_ids = [word2id.get(word, 1) for word in words]  # 1 is [UNK] token
            X_words.append(words_ids)

            pos_ids = [
                self.pos2id.get(pos, self.pos2id["<UNK>"])
                for pos in feats[n_feats_idx:]
            ]
            X_pos.append(pos_ids)

            Y_act.append(self.action2id[sample.transition.action])

            if sample.transition.dependency is not None:
                Y_deps.append(self.dep2id.get(sample.transition.dependency, 0))
                sample_weight_dep[i] = 1.0
            else:
                Y_deps.append(0)
                sample_weight_dep[i] = 0.0

        return (np.array(X_words, dtype=np.int32), np.array(X_pos, dtype=np.int32)), (
            np.array(Y_act, dtype=np.int32),
            np.array(Y_deps, dtype=np.int32),
        ), sample_weight_dep

    def _build_model(self, nfeats: int = 8):
        """
        Builds the MLP model architecture using the Keras Functional API.

        This method defines the layers and structure of the MLP, including input layers,
        hidden layers, and output layers. It also compiles the model with an appropriate
        loss function and optimizer.

        Returns:
            tf.keras.Model: The compiled Keras model.
        """

        word_input = layers.Input(shape=(nfeats // 2,), dtype="int32", name="word_ip")
        pos_input = layers.Input(shape=(nfeats // 2,), dtype="int32", name="pos_ip")

        word_emb = layers.Embedding(
            self.word_vectorizer.vocabulary_size(), self.word_emb_dim, name="word_emb"
        )(word_input)
        pos_emb = layers.Embedding(len(self.pos2id), 10, name="pos_emb")(pos_input)

        word_flat = layers.Flatten()(word_emb)
        pos_flat = layers.Flatten()(pos_emb)
        concat = layers.Concatenate()([word_flat, pos_flat])

        # Hidden layers
        hidden = layers.Dense(self.hidden_dim, activation="relu")(concat)
        hidden = layers.Dropout(0.2)(hidden)

        action_output = layers.Dense(
            len(self.action2id), activation="softmax", name="action"
        )(hidden)
        dep_output = layers.Dense(
            len(self.dep2id), activation="softmax", name="dependency"
        )(hidden)

        self.model = Model(
            inputs=[word_input, pos_input], outputs=[action_output, dep_output]
        )

        self.model.compile(
            loss={
                "action": "sparse_categorical_crossentropy",
                "dependency": "sparse_categorical_crossentropy",
            },
            metrics={"action": "accuracy", "dependency": "accuracy"},
            optimizer="adam",
        )

    def train(self, training_samples: list["Sample"], dev_samples: list["Sample"]):
        """
        Trains the MLP model using the provided training and development samples.

        This method prepares the training data by mapping samples to IDs suitable for
        embedding layers and then proceeds to compile and fit the Keras model.

        Parameters:
            training_samples (list[Sample]): A list of training samples for the parser.
            dev_samples (list[Sample]): A list of development samples used for model validation.
        """

        self._build_vocabularies(training_samples)

        X_train, y_train, sample_weight_dep_train = self._samples_to_arrays(training_samples)
        X_dev, y_dev, sample_weight_dep_dev = self._samples_to_arrays(dev_samples)

        sample_weights_dep_train = {
            "dependency": sample_weight_dep_train,
            "action": np.ones(len(training_samples), dtype=np.float32),
        }
        sample_weights_dep_dev = {
            "dependency": sample_weight_dep_dev,
            "action": np.ones(len(dev_samples), dtype=np.float32),
        }

        print(X_train[0:4], y_train[0:4])

        print(f"\n=== SAMPLE WEIGHT STATISTICS ===")
        print(
            f"Train samples with dependency labels: {np.sum(sample_weight_dep_train > 0)} / {len(sample_weight_dep_train)} ({100*np.mean(sample_weight_dep_train):.1f}%)"
        )
        print(
            f"Dev samples with dependency labels: {np.sum(sample_weight_dep_dev > 0)} / {len(sample_weight_dep_dev)} ({100*np.mean(sample_weight_dep_dev):.1f}%)"
        )

        # DEBUG: Check distribution of dependency labels in training data
        dep_labels_train = y_train[1][sample_weight_dep_train > 0]
        print(
            f"Unique dependency labels in training: {len(np.unique(dep_labels_train))}"
        )
        print(f"Most common labels: {np.bincount(dep_labels_train)[:10]}")
        print("=================================\n")

        self._build_model()
        if self.model is None:
            raise ValueError("Model is None")

        self.model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights_dep_train,
            validation_data=(
                X_dev,
                y_dev,
                sample_weights_dep_dev,
            ),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[
                EarlyStopping(
                    monitor="val_action_loss",
                    patience=4,
                    restore_best_weights=True,
                    mode="min",
                    verbose=1,
                ),
            ],
        )

    def evaluate(self, samples: list["Sample"]):
        """
        Evaluates the model's performance on a set of samples.

        This method is used to assess the accuracy of the model in predicting the correct
        transition and dependency types. The expected accuracy range is between 75% and 85%.

        Parameters:
            samples (list[Sample]): A list of samples to evaluate the model's performance.
        """
        X_eval, y_eval, sample_weight_dep_eval = self._samples_to_arrays(samples)

        sample_weights_dep_eval = {
            "dependency": sample_weight_dep_eval,
            "action": np.ones(len(samples), dtype=np.float32),
        }

        results = self.model.evaluate(X_eval, y_eval, sample_weight=sample_weights_dep_eval, return_dict=True)
        print(f"Evaluation results: {results}")

    def _create_initial_state_from_tokens(self, sent: list['Token']) -> 'State':
        """
        Creates the initial parsing state from a list of tokens.

        This method initializes the parsing state by setting up the stack, buffer,
        and arcs based on the provided tokens.

        Parameters:
            sent (list[Token]): A list of Token objects representing the sentence to be parsed.
        Returns:
            State: The initial parsing state.
        """
        return self.arc_eager.create_initial_state(sent)

    def _apply_action(self, state, action, dep_label=None):

        if action == self.arc_eager.LA or action == self.arc_eager.RA:
            if dep_label is None or dep_label == "<NONE>":
                print(
                    f"[WARNING] Arc action {action} has no valid dependency label: {dep_label}"
                )

        # Create transition object
        if action == self.arc_eager.SHIFT or action == self.arc_eager.REDUCE:
            transition = Transition(action) # type: ignore
        else:  # LEFT-ARC or RIGHT-ARC
            transition = Transition(action, dep_label)

        # Apply the transition (modifies state in-place)
        self.arc_eager.apply_transition(state, transition)

        return state

    def _is_action_valid(self, state: State, action: str) -> bool:
        """
        Checks if an action is valid for the given state.

        Parameters:
            state (State): The current parsing state
            action (str): The action to validate (SHIFT, REDUCE, LEFT-ARC, RIGHT-ARC)

        Returns:
            bool: True if the action is valid, False otherwise
        """
        if action == self.arc_eager.SHIFT:
            return len(state.B) > 0
        elif action == self.arc_eager.REDUCE:
            return self.arc_eager.REDUCE_is_valid(state)
        elif action == self.arc_eager.LA:
            return self.arc_eager.LA_is_valid(state)
        elif action == self.arc_eager.RA:
            return self.arc_eager.RA_is_valid(state)
        return False

    def run(self, sents: list[list["Token"]], nfeats=8) -> list[list["Token"]]:
        """
        Executes the model on a list of sentences to perform dependency parsing.

        Parameters:
            sents (list[list[Token]]): A list of sentences
            nfeats (int): Number of features to extract from stack and buffer (default is 8 -> 2 from stack, 2 from buffer)

        Returns:
            list[list[Token]]: Parsed sentences with head and deprel filled in
        """
        # Pre-compute word2id once
        vocab = self.word_vectorizer.get_vocabulary()
        word2id = {word: idx for idx, word in enumerate(vocab)}

        # Initialize states and track which sentence each belongs to
        states = [self.arc_eager.create_initial_state(sent) for sent in sents]
        state_to_sent_idx = {id(state): i for i, state in enumerate(states)}
        predicted_dep_labels = []
        # Parsing loop
        while states:
            X_words = []
            X_pos = []

            for state in states:
                # Extract features manually (matching training format)
                # Order: stack[-1], stack[-2], buffer[0], buffer[1]
                words = []
                pos_tags = []

                # Stack features (top 2 elements)
                if len(state.S) >= 1:
                    words.append(state.S[-1].form)
                    pos_tags.append(state.S[-1].upos)
                else:
                    words.append("<PAD>")
                    pos_tags.append("<PAD>")

                if len(state.S) >= 2:
                    words.append(state.S[-2].form)
                    pos_tags.append(state.S[-2].upos)
                else:
                    words.append("<PAD>")
                    pos_tags.append("<PAD>")

                # Buffer features (first 2 elements)
                if len(state.B) >= 1:
                    words.append(state.B[0].form)
                    pos_tags.append(state.B[0].upos)
                else:
                    words.append("<PAD>")
                    pos_tags.append("<PAD>")

                if len(state.B) >= 2:
                    words.append(state.B[1].form)
                    pos_tags.append(state.B[1].upos)
                else:
                    words.append("<PAD>")
                    pos_tags.append("<PAD>")

                # Convert to IDs
                words_ids = [word2id.get(word, 1) for word in words]
                pos_ids = [
                    self.pos2id.get(pos, self.pos2id["<UNK>"]) for pos in pos_tags
                ]

                X_words.append(words_ids)
                X_pos.append(pos_ids)

            X_words = np.array(X_words, dtype=np.int32)
            X_pos = np.array(X_pos, dtype=np.int32)

            # Predict
            action_probs, dep_probs = self.model.predict([X_words, X_pos], verbose="0")

            # Sort and select
            sorted_actions_indices = np.argsort(action_probs, axis=1)[:, ::-1]
            best_deps = np.argmax(dep_probs, axis=1)

            new_states = []
            new_state_to_sent_idx = {}

            for i, state in enumerate(states):
                # Try actions in order of likelihood
                action_applied = False
                for action_idx in sorted_actions_indices[i]:
                    action_name = self.id2action[action_idx]

                    if self._is_action_valid(state, action_name):
                        # CRITICAL FIX: Only use dependency label for arc actions
                        if (
                            action_name == self.arc_eager.LA
                            or action_name == self.arc_eager.RA
                        ):
                            dep_label = self.id2dep[best_deps[i]]

                            # CRITICAL: Skip arc actions if model predicts <NONE>
                            if dep_label == "<NONE>":
                                continue  # Try next action

                            predicted_dep_labels.append((best_deps[i], dep_label))
                        else:
                            dep_label = None  # SHIFT and REDUCE don't use labels

                        self._apply_action(state, action_name, dep_label)
                        action_applied = True
                        break

                if not action_applied:
                    print(f"[WARNING] No valid action found for state!")

                # Check if state is final
                if not self.arc_eager.final_state(state):
                    new_states.append(state)
                    new_state_to_sent_idx[id(state)] = state_to_sent_idx[id(state)]
                else:
                    # Write arcs to tokens when state is final
                    sent_idx = state_to_sent_idx[id(state)]
                    self._write_arcs_to_tokens(sents[sent_idx], state.A)

            states = new_states
            state_to_sent_idx = new_state_to_sent_idx

        print(f"\n=== PREDICTION STATISTICS ===")
        print(f"Total arc predictions: {len(predicted_dep_labels)}")
        from collections import Counter

        label_counts = Counter([label for _, label in predicted_dep_labels])
        print(f"Most common predicted labels: {label_counts.most_common(10)}")

        # Check if <NONE> is being predicted
        label_id_counts = Counter([label_id for label_id, _ in predicted_dep_labels])
        print(f"Most common predicted label IDs: {label_id_counts.most_common(10)}")
        print("============================\n")

        return sents

    def _write_arcs_to_tokens(self, sent: list["Token"], arcs: set):
        """
        Writes the predicted arcs to the token objects.

        Parameters:
            sent (list[Token]): The sentence tokens
            arcs (set): Set of (head_id, deprel, dep_id) tuples from State.A
        """
        # Create a mapping from token id to token
        id_to_token = {token.id: token for token in sent}

        # Write each arc to the corresponding token
        # Arc format: (head_id, dependency_label, dependent_id)
        for arc in arcs:
            head_id, deprel, dep_id = arc
            if dep_id in id_to_token:
                id_to_token[dep_id].head = head_id
                id_to_token[dep_id].deprel = deprel

        # Verify that tokens without arcs get a default value
        for token in sent[1:]:  # Skip ROOT
            if token.head is None or token.head == "_":
                token.head = 0  # Attach to ROOT as fallback
            if token.deprel is None or token.deprel == "_":
                token.deprel = "dep"  # Generic dependency

if __name__ == "__main__":

    model = ParserMLP()
