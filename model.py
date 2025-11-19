from conllu_token import Token
from algorithm import Sample, State, Transition
from algorithm import ArcEager
import numpy as np
from keras import layers, Model
from keras.utils import plot_model
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.optimizers.legacy import Adam
from state import FeatureExtractor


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
        nfeats: tuple[int, int] = (2, 2),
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
        self.nstack_feats, self.nbuffer_feats = nfeats
        self.feature_extractor = FeatureExtractor(
            n_stack=self.nstack_feats, n_buffer=self.nbuffer_feats
        )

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

        X_train, y_train, sample_weight_dep_train = self._samples_to_arrays(
            training_samples
        )
        X_dev, y_dev, sample_weight_dep_dev = self._samples_to_arrays(dev_samples)

        sample_weights_dep_train = {
            "dependency": sample_weight_dep_train,
            "action": np.ones(len(training_samples), dtype=np.float32),
        }
        sample_weights_dep_dev = {
            "dependency": sample_weight_dep_dev,
            "action": np.ones(len(dev_samples), dtype=np.float32),
        }

        self._build_model()
        if self.model is None:
            raise ValueError("Model is None")

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-4
            ),
        ]
        print("training sample 0 features:", X_train[0])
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
            callbacks=callbacks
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

        results = self.model.evaluate(
            X_eval, y_eval, sample_weight=sample_weights_dep_eval, return_dict=True
        )
        print(f"Evaluation results: {results}")

    def run(self, sents: list[list["Token"]]) -> list[list["Token"]]:
        """
        Executes the model on a list of sentences to perform dependency parsing.

        Parameters:
            sents (list[list[Token]]): A list of sentences

        Returns:
            list[list[Token]]: Parsed sentences with head and deprel filled in
        """
        # Pre-compute word2id once
        vocab = self.word_vectorizer.get_vocabulary()
        word2id = {word: idx for idx, word in enumerate(vocab)}

        # Initialize states and track which sentence each belongs to
        states = [self.arc_eager.create_initial_state(sent) for sent in sents]
        state_to_sent_idx = {id(state): i for i, state in enumerate(states)}

        # Parsing loop
        while states:
            X_features = []

            for state in states:
                # Extract features manually (matching training format)
                words = []
                pos_tags = []

                # Stack features (top 2)
                for i in range(self.nstack_feats, 0, -1):
                    if len(state.S) >= i:
                        words.append(state.S[-i].form)
                        pos_tags.append(state.S[-i].upos)
                    else:
                        words.append("<PAD>")
                        pos_tags.append("<PAD>")

                # Buffer features (first 2)
                for i in range(self.nbuffer_feats):
                    if len(state.B) > i:
                        words.append(state.B[i].form)
                        pos_tags.append(state.B[i].upos)
                    else:
                        words.append("<PAD>")
                        pos_tags.append("<PAD>")

                # Convert to IDs
                word_ids = [word2id.get(word, 1) for word in words]
                pos_ids = [
                    self.pos2id.get(pos, self.pos2id["<UNK>"]) for pos in pos_tags
                ]

                # Combine into single feature vector
                X_features.append(word_ids + pos_ids)

            X_features = np.array(X_features, dtype=np.int32)

            # Predict with single input
            action_probs, dep_probs = self.model.predict(X_features, verbose=0)

            # Sort and select
            sorted_actions_indices = np.argsort(action_probs, axis=1)[:, ::-1]
            dep_probs[:, 0] = -np.inf
            best_deps = np.argmax(dep_probs, axis=1)

            new_states = []
            new_state_to_sent_idx = {}

            for i, state in enumerate(states):
                # Try actions in order of likelihood
                action_applied = False
                for action_idx in sorted_actions_indices[i]:
                    action_name = self.id2action[action_idx]

                    if self._is_action_valid(state, action_name):
                        # Only use dependency label for arc actions
                        if (
                            action_name == self.arc_eager.LA
                            or action_name == self.arc_eager.RA
                        ):
                            dep_label = self.id2dep[best_deps[i]]

                            # Skip arc actions if model predicts <NONE>
                            if dep_label == "<NONE>":
                                continue  # Try next action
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

        return sents

    def _build_vocabularies(self, samples: list["Sample"]):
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

        n_feats_idx = (
            self.nstack_feats + self.nbuffer_feats
        )  # Number of features expected from state_to_feats

        for sample in samples:
            feats = sample.state_to_feats(
                nbuffer_feats=self.nbuffer_feats, nstack_feats=self.nstack_feats
            )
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

    def _samples_to_arrays(self, samples: list["Sample"]):
        """
        Transforms samples into a single feature array.
        """
        vocab = self.word_vectorizer.get_vocabulary()
        word2id = {word: idx for idx, word in enumerate(vocab)}

        X_features = []
        Y_act = []
        Y_deps = []
        sample_weight_dep = np.zeros(len(samples), dtype=np.float32)

        for i, sample in enumerate(samples):
            feats = sample.state_to_feats(
                nbuffer_feats=self.nbuffer_feats, nstack_feats=self.nstack_feats
            )

            n_feats_idx = self.nstack_feats + self.nbuffer_feats

            # Convert words to IDs
            words = feats[:n_feats_idx]
            word_ids = [word2id.get(word, 1) for word in words]

            # Convert POS to IDs
            pos_tags = feats[n_feats_idx:]
            pos_ids = [self.pos2id.get(pos, self.pos2id["<UNK>"]) for pos in pos_tags]

            # Combine into single feature vector
            X_features.append(word_ids + pos_ids)

            Y_act.append(self.action2id[sample.transition.action])

            if sample.transition.dependency is not None:
                Y_deps.append(self.dep2id.get(sample.transition.dependency, 0))
                sample_weight_dep[i] = 2.0
            else:
                Y_deps.append(0)
                sample_weight_dep[i] = 0.2

        return (
            np.array(X_features, dtype=np.int32),  # Single X array
            (np.array(Y_act, dtype=np.int32), np.array(Y_deps, dtype=np.int32)),
            sample_weight_dep,
        )

    def _build_model(self):
        """
        Builds the MLP model architecture using the Keras Functional API.

        This method defines the layers and structure of the MLP, including input layers,
        hidden layers, and output layers. It also compiles the model with an appropriate
        loss function and optimizer.

        Returns:
            tf.keras.Model: The compiled Keras model.
        """

        feature_input = layers.Input(
            shape=(self.nstack_feats * 2 + self.nbuffer_feats * 2,),
            dtype="int32",
            name="feature_ip",
        )

        n_word_feats = self.nstack_feats + self.nbuffer_feats
        word_features = feature_input[:, :n_word_feats]
        pos_features = feature_input[:, n_word_feats:]

        # Separate embeddings
        word_emb = layers.Embedding(
            self.word_vectorizer.vocabulary_size(), self.word_emb_dim, name="word_emb"
        )(word_features)

        pos_emb = layers.Embedding(len(self.pos2id), 10, name="pos_emb")(pos_features)

        word_flat = layers.Flatten()(word_emb)
        pos_flat = layers.Flatten()(pos_emb)
        concat = layers.Concatenate()([word_flat, pos_flat])

        # Hidden layers
        hidden = layers.Dense(self.hidden_dim, activation="relu")(concat)
        hidden = layers.Dropout(0.2)(hidden)
        hidden2 = layers.Dense(self.hidden_dim // 2, activation="relu")(hidden)
        hidden2 = layers.Dropout(0.2)(hidden2)

        action_output = layers.Dense(
            len(self.action2id), activation="softmax", name="action"
        )(hidden2)
        dep_output = layers.Dense(
            len(self.dep2id), activation="softmax", name="dependency"
        )(hidden2)

        self.model = Model(inputs=feature_input, outputs=[action_output, dep_output])

        self.model.compile(
            loss={
                "action": "sparse_categorical_crossentropy",
                "dependency": "sparse_categorical_crossentropy",
            },
            loss_weights={"action": 1.0, "dependency": 2.0},
            weighted_metrics={"action": "accuracy", "dependency": "accuracy"},
            metrics={"action": "accuracy", "dependency": "accuracy"},
            optimizer=Adam(learning_rate=0.0001),
        )

        self.model.summary()

    def _create_initial_state_from_tokens(self, sent: list["Token"]) -> "State":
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
            transition = Transition(action)  # type: ignore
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

    def _write_arcs_to_tokens(self, sent: list["Token"], arcs: set):
        id_to_token = {token.id: token for token in sent}

        for arc in arcs:
            head_id, deprel, dep_id = arc
            if dep_id in id_to_token:
                id_to_token[dep_id].head = head_id
                id_to_token[dep_id].deprel = deprel
