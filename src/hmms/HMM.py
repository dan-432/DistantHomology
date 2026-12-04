"""
date: 03-12-2026
author: Daniel Dachs

This module contains the implementation of a Hidden Markov Model (HMM) class. 
Initially, this class provides the basic functions to parse HMM files."""

import random
from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np


class Alphabet(Enum):
    """Residue alphabets that can appear in the ALPH header line of a HMMER3 file."""
    DNA = "ACGT"
    RNA = "ACGU"
    AMINO = "ACDEFGHIKLMNPQRSTVWY"

    @property
    def symbols(self):
        return tuple(self.value)

    @property
    def size(self):
        return len(self.value)

    @classmethod
    def from_name(cls, name):
        """Maps the header string (e.g. 'RNA', 'DNA', 'amino') to an Alphabet."""
        try:
            return cls[name.strip().upper()]
        except KeyError:
            raise ValueError(f"Unsupported alphabet in HMM file: {name!r}")


class Transition(IntEnum):
    """Column order of the transition line in a HMMER3 file."""
    MM = 0  # match  k -> match  k+1
    MI = 1  # match  k -> insert k
    MD = 2  # match  k -> delete k+1
    IM = 3  # insert k -> match  k+1
    II = 4  # insert k -> insert k
    DM = 5  # delete k -> match  k+1
    DD = 6  # delete k -> delete k+1


class State:
    def __init__(self, next_match_state=None, insert_state=None, next_delete_state=None, transition_to_next_match=1.0, transition_to_insert=0.0, transition_to_next_delete=0.0):
        """
        Initializes a State object with the given transition probabilities.

        :param next_match_state: The next match state to transition to.
        :param next_insert_state: The next insert state to transition to.
        :param next_delete_state: The next delete state to transition to.
        """
        self.next_match_state = next_match_state
        self.insert_state = insert_state
        self.next_delete_state = next_delete_state

        self.set_transitions(transition_to_next_match, transition_to_insert, transition_to_next_delete)

    def set_transitions(self, transition_to_next_match, transition_to_insert, transition_to_next_delete):
        """
        Sets the transition probabilities for the delete state.

        :param transition_to_next_match: Probability of transitioning to the next match state.
        :param transition_to_insert: Probability of transitioning to the next insert state.
        :param transition_to_next_delete: Probability of transitioning to the next delete state.
        """
        self.transition_to_next_match = transition_to_next_match
        self.transition_to_insert = transition_to_insert
        self.transition_to_next_delete = transition_to_next_delete

        # check that the sum of transition probabilities is 1
        if not (0.99 <= self.transition_to_next_match + self.transition_to_insert + self.transition_to_next_delete <= 1.01):
            raise ValueError("Transition probabilities must sum to 1. Remember these are encoded in log space, so exponentiate them first.")

class EmissionState(State):
    def __init__(self, emission_probs, transition_to_next_match=1.0, transition_to_insert=0.0, transition_to_next_delete=0.0, next_match_state=None, next_insert_state=None, next_delete_state=None):
        """
        Initializes a State object with the given emission probabilities.

        :param emission_probs: The emission probabilities for the match state.
        """
        self.set_emissions(emission_probs)
        # keyword args: State's positional order is (states..., transitions...), the reverse of ours
        super().__init__(next_match_state=next_match_state,
                         insert_state=next_insert_state,
                         next_delete_state=next_delete_state,
                         transition_to_next_match=transition_to_next_match,
                         transition_to_insert=transition_to_insert,
                         transition_to_next_delete=transition_to_next_delete)

    def set_emissions(self, emission_probs):
        """
        Sets the emission probabilities for the match state.

        :param emission_probs: A dictionary of emission probabilities.
        """
        self.emissions = emission_probs

        # check that the sum of emission probabilities is 1
        # (all zeros is allowed: the begin node is non-emitting)
        total = sum(self.emissions.values())
        if total != 0.0 and not (0.99 <= total <= 1.01):
            raise ValueError("Emission probabilities must sum to 1. Remember these are encoded in log space, so exponentiate them first.")

    def get_emissions(self):
        """
        Returns the emission probabilities for the match state.

        :return: A dictionary of emission probabilities.
        """
        return self.emissions

    def emmit(self):
        """
        Generates an emission based on the emission probabilities.

        :return: A randomly selected emission based on the probabilities.
        """
        emissions = list(self.emissions.keys())
        probabilities = list(self.emissions.values())
        if sum(probabilities) == 0.0:
            return None  # non-emitting state (the begin node)
        return random.choices(emissions, weights=probabilities)[0]

    def score(self, emission):
        """
        Returns the score (probability) of a given emission.

        :param emission: The emission to score.
        :return: The probability of the emission.
        """
        return self.emissions.get(emission, 0.0)

class DeleteState(State):
    def __init__(self, transition_to_next_match=1.0, transition_to_next_delete=0.0, next_match_state=None, next_delete_state=None):
        """
        Initializes a DeleteState object.
        This state does not emit any symbols and is used to model deletions in the HMM.
        Just has to transition to the next match or delete state.
        """
        super().__init__(next_match_state, None, next_delete_state, transition_to_next_match, 0.0, transition_to_next_delete)

    def step(self):
        """
        Probabilistically determines the next state based on the transition probabilities.
        :return: (The next state to transition to, or none if the end of the HMM is reached, emitted symbol in this case always None)
        """
        rand_val = random.random()
        if rand_val < self.transition_to_next_match:
            return (self.next_match_state, None)
        else:
            return (self.next_delete_state, None)

class InsertState(EmissionState):
    def __init__(self, emission_probs, transition_to_next_match=1.0, transition_to_insert=0.0, next_match_state=None, insert_state=None):
        """
        Initializes an InsertState object.
        This state emits symbols based on the provided emission probabilities and can transition to the next match, insert, or delete state.
        """
        super().__init__(emission_probs, 
                         transition_to_next_match=transition_to_next_match, 
                         transition_to_insert=transition_to_insert, 
                         transition_to_next_delete=0.0, 
                         next_match_state=next_match_state, 
                         next_insert_state=insert_state, 
                         next_delete_state=None)

    def step(self):
        """
        Probabilistically determines the next state based on the transition probabilities.
        :return: (The next state to transition to, or none if the end of the HMM is reached,
                    the symbol emitted by this insert state)
        """
        emitted = self.emmit()
        rand_val = random.random()
        if rand_val < self.transition_to_next_match:
            return (self.next_match_state, emitted)
        else:
            return (self.insert_state, emitted)

class MatchState(EmissionState):
    def __init__(self, emission_probs, transition_to_next_match=1.0, transition_to_insert=0.0, transition_to_next_delete=0.0, next_match_state=None, insert_state=None, next_delete_state=None):
        """
        Initializes a MatchState object.
        This state emits symbols based on the provided emission probabilities and can transition to the next match, insert, or delete state.
        """
        super().__init__(emission_probs, 
                         transition_to_next_match=transition_to_next_match, 
                         transition_to_insert=transition_to_insert, 
                         transition_to_next_delete=transition_to_next_delete, 
                         next_match_state=next_match_state, 
                         next_insert_state=insert_state, 
                         next_delete_state=next_delete_state)

    def step(self):
        """
        Probabilistically determines the next state based on the transition probabilities.
        :return: (The next state to transition to, or none if the end of the HMM is reached,
                    any emitted symbol if the next state is an emission state, or none if the next state is a delete state)
        """
        # a match state always emits its own symbol, whichever transition is taken next
        emitted = self.emmit()
        rand_val = random.random()
        if rand_val < self.transition_to_next_match:
            return (self.next_match_state, emitted)
        elif rand_val < self.transition_to_next_match + self.transition_to_insert:
            return (self.insert_state, emitted)
        else:
            return (self.next_delete_state, emitted)

    

class node:
    def __init__(self,
                 next_node=None,
                 number=-1,
                 match_emmission_probs={},
                 insert_emmission_probs={},
                 probability_mn_to_mn_plus_1 = 0.0,
                 probability_mn_to_in = 0.0,
                 probability_mn_to_dn_plus_1 = 0.0,
                 probability_in_to_mn_plus_1 = 0.0,
                 probability_in_to_in = 0.0,
                 probability_dn_to_mn_plus_1 = 0.0,
                 probability_dn_to_d_plus_1 = 0.0,
                 map = -1,
                 cons = None,
                 rf = None,
                 mm = None,
                 cs = None):
        """
        Initializes a node object.
        """

        self.next_node = next_node
        self.number = number
        self.set_match_state(match_emmission_probs, probability_mn_to_mn_plus_1, probability_mn_to_in, probability_mn_to_dn_plus_1)
        self.set_insert_state(insert_emmission_probs, probability_in_to_mn_plus_1, probability_in_to_in)
        self.set_delete_state(probability_dn_to_mn_plus_1, probability_dn_to_d_plus_1)

        # M_n -> I_n and the I_n -> I_n self-loop both target this node's own insert
        # state, which only exists once it has been built, so link them afterwards.
        self.match_state.insert_state = self.insert_state
        self.insert_state.insert_state = self.insert_state

        self.map = map
        self.cons = cons
        self.rf = rf
        self.mm = mm
        self.cs = cs

    def set_match_state(self, match_emmission_probs, probability_mn_to_mn_plus_1, probability_mn_to_in, probability_mn_to_dn_plus_1):
        """
        Sets the match state for the node.

        :param state: The match state to be set.
        """
        self.match_state = MatchState(match_emmission_probs, probability_mn_to_mn_plus_1, probability_mn_to_in, probability_mn_to_dn_plus_1, 
                                      self.next_node.match_state if self.next_node else None,
                                      None,  # own insert state, linked in __init__
                                      self.next_node.delete_state if self.next_node else None)

    def set_insert_state(self, insert_emmission_probs, probability_in_to_mn_plus_1, probability_in_to_in):
        """
        Sets the insert state for the node.

        :param state: The insert state to be set.
        """
        self.insert_state = InsertState(insert_emmission_probs, probability_in_to_mn_plus_1, probability_in_to_in,
                                        self.next_node.match_state if self.next_node else None,
                                        None)  # self-loop, linked in __init__

    def set_delete_state(self, probability_dn_to_mn_plus_1, probability_dn_to_d_plus_1):
        """
        Sets the delete state for the node.

        :param state: The delete state to be set.
        """
        self.delete_state = DeleteState(probability_dn_to_mn_plus_1, probability_dn_to_d_plus_1,
                                        self.next_node.match_state if self.next_node else None, 
                                        self.next_node.delete_state if self.next_node else None)


@dataclass
class HMMMatrices:
    """
    Raw numpy representation of a single HMMER3 model, as read from the file.

    Row 0 of every array is the begin node, rows 1..length are the real nodes.
    All parameters have already been converted from negative natural log
    probabilities to plain probabilities (exp(-x), with '*' -> 0.0).
    """
    name: str
    acc: str
    desc: str
    length: int
    alphabet: Alphabet
    header: dict
    match_emissions: np.ndarray    # (length + 1, K), row 0 is all zeros (begin node)
    insert_emissions: np.ndarray   # (length + 1, K)
    transitions: np.ndarray        # (length + 1, 7), columns ordered as Transition
    compo: np.ndarray = None       # (K,) average match emissions, None if no COMPO line
    map: list = None               # per node (index 0 = begin): int or None
    cons: list = None
    rf: list = None
    mm: list = None
    cs: list = None


class HMM:
    def __init__(self):
        """
        Initializes the HMM object
        """
        self.begin_node = None
        self.nodes = []
        self.alphabet = None
        self.name = None
        self.acc = None
        self.desc = None
        self.length = 0
        self.compo = None

    def parse_matrix(self, hmm_matrix):
        """
        Builds the node graph from an HMMMatrices object.
        Does so backwads, starting from the last node and working to the first node.
        """
        self.alphabet = hmm_matrix.alphabet
        self.name = hmm_matrix.name
        self.acc = hmm_matrix.acc
        self.desc = hmm_matrix.desc
        self.length = hmm_matrix.length
        self.compo = hmm_matrix.compo

        symbols = hmm_matrix.alphabet.symbols
        trans = hmm_matrix.transitions

        nodes_backwards = []
        next_node = None
        for i in range(hmm_matrix.length, -1, -1):
            t = trans[i]
            current = node(
                next_node=next_node,
                number=i,
                match_emmission_probs=dict(zip(symbols, hmm_matrix.match_emissions[i].tolist())),
                insert_emmission_probs=dict(zip(symbols, hmm_matrix.insert_emissions[i].tolist())),
                probability_mn_to_mn_plus_1=float(t[Transition.MM]),
                probability_mn_to_in=float(t[Transition.MI]),
                probability_mn_to_dn_plus_1=float(t[Transition.MD]),
                probability_in_to_mn_plus_1=float(t[Transition.IM]),
                probability_in_to_in=float(t[Transition.II]),
                probability_dn_to_mn_plus_1=float(t[Transition.DM]),
                probability_dn_to_d_plus_1=float(t[Transition.DD]),
                map=hmm_matrix.map[i] if hmm_matrix.map[i] is not None else -1,
                cons=hmm_matrix.cons[i],
                rf=hmm_matrix.rf[i],
                mm=hmm_matrix.mm[i],
                cs=hmm_matrix.cs[i],
            )
            nodes_backwards.append(current)
            next_node = current

        self.nodes = nodes_backwards[::-1]
        self.begin_node = self.nodes[0]

    def emit_sequence(self, max_length=1000):
        """
        Generates a sequence of emissions from the HMM.

        :return: A string representing the emitted sequence.
        """
        current_state = self.begin_node.match_state  # start at the begin node's match state
        emitted_sequence = []

        while len(emitted_sequence) < max_length:
            current_state, emitted_symbol = current_state.step()
            if emitted_symbol is not None:
                emitted_sequence.append(emitted_symbol)
            if current_state is None:
                break  # reached the end of the HMM

        return ''.join(emitted_sequence)


def _neglog_to_prob(tokens):
    """Converts HMMER3 negative natural log strings ('*' = -log(0)) to probabilities."""
    values = np.array([np.inf if tok == "*" else float(tok) for tok in tokens])
    return np.exp(-values)


def _split_hmmer3_blocks(lines):
    """
    Yields the lines of each HMMER3 model in the file (header line through to,
    but not including, the closing '//'). Anything outside a HMMER3 block,
    such as the INFERNAL1 CM, is ignored.
    """
    block = None
    for line in lines:
        if line.startswith("HMMER3/"):
            block = [line]
        elif block is not None:
            if line.strip() == "//":
                yield block
                block = None
            else:
                block.append(line)
    if block is not None:
        raise ValueError("HMMER3 record is missing its closing '//'")


def _parse_block(block):
    """Turns the lines of one HMMER3 record into an HMMMatrices object."""
    # header: everything up to the line starting with the 'HMM' keyword
    header = {}
    idx = 1
    while block[idx].split()[0] != "HMM":
        key, _, value = block[idx].strip().partition(" ")
        header[key] = value.strip()
        idx += 1

    alphabet = Alphabet.from_name(header["ALPH"])
    if tuple(block[idx].split()[1:]) != alphabet.symbols:
        raise ValueError(f"HMM column header {block[idx].split()[1:]} does not match alphabet {header['ALPH']}")
    k = alphabet.size
    length = int(header["LENG"])

    # skip the transition header line (m->m m->i ...), keep the data lines
    body = [line for line in block[idx + 2:] if line.strip()]

    compo = None
    if body[0].split()[0] == "COMPO":
        compo = _neglog_to_prob(body[0].split()[1:1 + k])
        body = body[1:]

    if len(body) != 2 + 3 * length:
        raise ValueError(f"{header.get('NAME')}: expected {2 + 3 * length} data lines, found {len(body)}")

    match_emissions = np.zeros((length + 1, k))   # row 0 (begin node) stays all zeros
    insert_emissions = np.zeros((length + 1, k))
    transitions = np.zeros((length + 1, len(Transition)))

    # annotation columns follow the match emissions in this order; '-' means absent
    annotation_fields = ["MAP", "CONS", "RF", "MM", "CS"]
    enabled = {f: header.get(f, "no") == "yes" for f in annotation_fields}
    annotations = {f: [None] * (length + 1) for f in annotation_fields}

    # begin node (node 0) only has an insert emission line and a transition line
    insert_emissions[0] = _neglog_to_prob(body[0].split()[:k])
    transitions[0] = _neglog_to_prob(body[1].split()[:len(Transition)])

    for node_number in range(1, length + 1):
        match_line, insert_line, trans_line = body[2 + 3 * (node_number - 1): 2 + 3 * node_number]

        tokens = match_line.split()
        if int(tokens[0]) != node_number:
            raise ValueError(f"{header.get('NAME')}: expected node {node_number}, found node {tokens[0]}")
        match_emissions[node_number] = _neglog_to_prob(tokens[1:1 + k])
        for field, token in zip(annotation_fields, tokens[1 + k:1 + k + len(annotation_fields)]):
            if enabled[field]:
                annotations[field][node_number] = int(token) if field == "MAP" else token

        insert_emissions[node_number] = _neglog_to_prob(insert_line.split()[:k])
        transitions[node_number] = _neglog_to_prob(trans_line.split()[:len(Transition)])

    return HMMMatrices(
        name=header.get("NAME"),
        acc=header.get("ACC"),
        desc=header.get("DESC"),
        length=length,
        alphabet=alphabet,
        header=header,
        match_emissions=match_emissions,
        insert_emissions=insert_emissions,
        transitions=transitions,
        compo=compo,
        map=annotations["MAP"],
        cons=annotations["CONS"],
        rf=annotations["RF"],
        mm=annotations["MM"],
        cs=annotations["CS"],
    )


def parse_HMM_file(hmm_file_path):
    """
    Parses an HMM file and returns a list of HMM objects, one per HMMER3 record.
    Any other content in the file (e.g. an INFERNAL1 CM) is ignored.

    :param hmm_file_path: Path to the HMM file.
    :return: A list of HMM objects populated with states, transitions, and emissions.
    """
    with open(hmm_file_path) as handle:
        lines = handle.read().splitlines()

    hmms = []
    for block in _split_hmmer3_blocks(lines):
        hmm = HMM()
        hmm.parse_matrix(_parse_block(block))
        hmms.append(hmm)
    return hmms