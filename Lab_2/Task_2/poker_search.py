import copy
import heapq
from collections import deque
import poker_environment as pe_
from poker_environment import BETTING_ACTIONS

MAX_HANDS = 4
INIT_STACK = 400
TARGET = 500          
ACTION_ORDER = ['BET5', 'BET10', 'BET25', 'CALL', 'FOLD']

ALLOW_OPENING_CALL = False


class PokerPlayer(object):
    def __init__(self, current_hand_=None, stack_=300, action_=None, action_value_=None):
        self.current_hand = current_hand_
        self.current_hand_type = []
        self.current_hand_strength = []
        self.stack = stack_
        self.action = action_
        self.action_value = action_value_

    def evaluate_hand(self):
        self.current_hand_type = pe_.identify_hand(self.current_hand)
        self.current_hand_strength = (pe_.Types[self.current_hand_type[0]] * len(pe_.Ranks)
                                      + pe_.Ranks[self.current_hand_type[1]])

    def get_actions(self):
        actions_ = set()
        for a in ACTION_ORDER:
            if a[:3] == 'BET' and int(a[3:]) >= self.stack:
                actions_.add('FOLD')
            else:
                actions_.add(a)
        return [a for a in ACTION_ORDER if a in actions_]      # ordered list


class GameState(object):
    def __init__(self, nn_current_hand_=None, nn_current_bidding_=None, phase_=None, pot_=None,
                 acting_agent_=None, parent_state_=None, children_state_=None,
                 agent_=None, opponent_=None):
        self.nn_current_hand = nn_current_hand_
        self.nn_current_bidding = nn_current_bidding_
        self.phase = phase_
        self.pot = pot_
        self.acting_agent = acting_agent_
        self.parent_state = parent_state_
        self.children = children_state_
        self.agent = agent_
        self.opponent = opponent_
        self.showdown_info = None
        self.n_bets = 0         
        self.depth = 0          

    def dealing_cards_fixed(self):
        self.agent.current_hand = pe_.fixed_hands[self.nn_current_hand][0]
        self.agent.evaluate_hand()
        self.opponent.current_hand = pe_.fixed_hands[self.nn_current_hand][1]
        self.opponent.evaluate_hand()

    def showdown(self):
        if self.agent.current_hand_strength == self.opponent.current_hand_strength:
            self.showdown_info = 'draw'
            if self.acting_agent == 'agent':
                self.agent.stack += (self.pot - 5) / 2. + 5
                self.opponent.stack += (self.pot - 5) / 2.
            else:
                self.agent.stack += (self.pot - 5) / 2.
                self.opponent.stack += (self.pot - 5) / 2. + 5
        elif self.agent.current_hand_strength > self.opponent.current_hand_strength:
            self.showdown_info = 'agent win'
            self.agent.stack += self.pot
        else:
            self.showdown_info = 'opponent win'
            self.opponent.stack += self.pot

    def action_label(self):
        """Short description of the action that created this state"""
        if self.acting_agent == 'agent':
            return 'agent ' + str(self.agent.action)
        return 'opp ' + str(self.opponent.action) + (str(self.opponent.action_value)
                                                     if self.opponent.action == 'BET' else '')


def copy_state(s):
    c = copy.copy(s)
    c.agent = copy.copy(s.agent)
    c.opponent = copy.copy(s.opponent)
    return c


def get_next_states(last_state):
    """Successor function (same logic as the example, with ordered actions + n_bets/depth)."""
    if (last_state.phase == 'SHOWDOWN' or last_state.acting_agent == 'opponent'
            or last_state.phase == 'INIT_DEALING'):
        states = []
        opening = last_state.phase in ('SHOWDOWN', 'INIT_DEALING')
        for _action_ in last_state.agent.get_actions():
            if opening and _action_ == 'CALL' and not ALLOW_OPENING_CALL:
                continue
            _state_ = copy_state(last_state)
            _state_.acting_agent = 'agent'
            _state_.depth = last_state.depth + 1
            if last_state.phase in ('SHOWDOWN', 'INIT_DEALING'):
                _state_.dealing_cards_fixed()

            if _action_ == 'CALL':
                _state_.phase = 'SHOWDOWN'
                _state_.agent.action = _action_
                pay = min(5, _state_.agent.stack)
                _state_.agent.action_value = pay
                _state_.agent.stack -= pay
                _state_.pot += pay
                _state_.showdown()
                _state_.nn_current_hand += 1
                _state_.nn_current_bidding = 0
                _state_.pot = 0
            elif _action_ == 'FOLD':
                _state_.phase = 'SHOWDOWN'
                _state_.agent.action = _action_
                _state_.opponent.stack += _state_.pot
                _state_.nn_current_hand += 1
                _state_.nn_current_bidding = 0
                _state_.pot = 0
            elif _action_ in BETTING_ACTIONS:
                _state_.phase = 'BIDDING'
                _state_.agent.action = _action_
                _state_.agent.action_value = int(_action_[3:])
                _state_.agent.stack -= int(_action_[3:])
                _state_.pot += int(_action_[3:])
                _state_.nn_current_bidding += 1
                _state_.n_bets += 1
            _state_.parent_state = last_state
            states.append(_state_)
        return states

    elif last_state.phase == 'BIDDING' and last_state.acting_agent == 'agent':
        _state_ = copy_state(last_state)
        _state_.acting_agent = 'opponent'
        _state_.depth = last_state.depth + 1
        opp_action, opp_value = pe_.poker_strategy_example(
            last_state.opponent.current_hand_type[0], last_state.opponent.current_hand_type[1],
            last_state.opponent.stack, last_state.agent.action, last_state.agent.action_value,
            last_state.agent.stack, last_state.pot, last_state.nn_current_bidding)

        if opp_action == 'CALL':
            _state_.phase = 'SHOWDOWN'
            _state_.opponent.action = opp_action
            pay = min(5, _state_.opponent.stack)
            _state_.opponent.action_value = pay
            _state_.opponent.stack -= pay
            _state_.pot += pay
            _state_.showdown()
            _state_.nn_current_hand += 1
            _state_.nn_current_bidding = 0
            _state_.pot = 0
        elif opp_action == 'FOLD':
            _state_.phase = 'SHOWDOWN'
            _state_.opponent.action = opp_action
            _state_.agent.stack += _state_.pot
            _state_.nn_current_hand += 1
            _state_.nn_current_bidding = 0
            _state_.pot = 0
        elif opp_action + str(opp_value) in BETTING_ACTIONS:
            _state_.phase = 'BIDDING'
            _state_.opponent.action = opp_action
            _state_.opponent.action_value = opp_value
            _state_.opponent.stack -= opp_value
            _state_.pot += opp_value
            _state_.nn_current_bidding += 1
            _state_.n_bets += 1
        else:
            raise ValueError('unknown opponent action')
        _state_.parent_state = last_state
        return [_state_]
    return []


def make_init_state():
    a = PokerPlayer(stack_=INIT_STACK)
    o = PokerPlayer(stack_=INIT_STACK)
    return GameState(0, 0, 'INIT_DEALING', 0, None, agent_=a, opponent_=o)


def is_terminal(s):
    """A branch terminates after a COMPLETED hand if: goal reached, 4 hands done, or someone is broke."""
    if s.phase != 'SHOWDOWN':
        return False
    return (s.agent.stack > TARGET or s.nn_current_hand >= MAX_HANDS
            or s.agent.stack <= 0 or s.opponent.stack <= 0)


def is_goal(s):
    return s.phase == 'SHOWDOWN' and s.agent.stack > TARGET


def path_to(s):
    p = []
    while s.parent_state is not None:
        p.append(s)
        s = s.parent_state
    return p[::-1]


# ------------------------------------------------------------------ 2a
def count_all_states(prune_at_goal=False):
    """Expand the whole tree (no search order needed). Returns total generated states."""
    root = make_init_state()
    total, stack, per_hand = 1, [root], {}
    while stack:
        s = stack.pop()
        if s.phase == 'SHOWDOWN' and s.nn_current_hand >= MAX_HANDS:
            continue
        if prune_at_goal and is_goal(s):
            continue
        for c in get_next_states(s):
            total += 1
            stack.append(c)
            if c.phase == 'SHOWDOWN':
                per_hand[c.nn_current_hand] = per_hand.get(c.nn_current_hand, 0) + 1
    return total, per_hand


# ------------------------------------------------------------------ 2b
def bfs():
    root = make_init_state()
    frontier, expanded, generated = deque([root]), 0, 1
    while frontier:
        s = frontier.popleft()
        if is_goal(s):
            return s, expanded, generated
        if is_terminal(s):
            continue
        expanded += 1
        for c in get_next_states(s):
            generated += 1
            frontier.append(c)
    return None, expanded, generated


def dfs():
    root = make_init_state()
    frontier, expanded, generated = [root], 0, 1
    while frontier:
        s = frontier.pop()
        if is_goal(s):
            return s, expanded, generated
        if is_terminal(s):
            continue
        expanded += 1
        # reversed so that the FIRST action in ACTION_ORDER is explored first
        for c in reversed(get_next_states(s)):
            generated += 1
            frontier.append(c)
    return None, expanded, generated


# ------------------------------------------------------------------ 2c
def heuristic(s):
    """Optimistic estimate of the number of betting actions still needed.
    - the pot is counted as already won,
    - 5 coins per remaining hand come free (an opponent CALL adds 5 to the pot without a bet),
    - one betting action adds at most 25 coins to the pot -> divide by 25.
    So h never overestimates the remaining bets (admissible; checked on the full game tree)."""
    hands_left = max(0, MAX_HANDS - s.nn_current_hand)
    need = TARGET - (s.agent.stack + s.pot) - 5 * hands_left
    return max(0.0, need) / 25.0


def best_first(use_g=True):
    """use_g=True -> A*  (f = g + h, g = total bets so far);  use_g=False -> Greedy (f = h)."""
    root = make_init_state()
    counter, expanded, generated = 0, 0, 1
    pq = [(heuristic(root), counter, root)]
    while pq:
        _, _, s = heapq.heappop(pq)
        if is_goal(s):
            return s, expanded, generated
        if is_terminal(s):
            continue
        expanded += 1
        for c in get_next_states(s):
            generated += 1
            counter += 1
            f = heuristic(c) + (c.n_bets if use_g else 0)
            heapq.heappush(pq, (f, counter, c))
    return None, expanded, generated


def report(name, result):
    s, expanded, generated = result
    print(f'--- {name} ---')
    print('success:', s is not None, '| expanded:', expanded, '| generated:', generated)
    if s is None:
        return
    print('agent stack:', s.agent.stack, '| completed hands:', s.nn_current_hand,
          '| total bets:', s.n_bets)
    for st in path_to(s):
        print(f'   hand {st.nn_current_hand:d} | {st.action_label():<14}| phase={st.phase:<8} '
              f'agent={st.agent.stack} opp={st.opponent.stack}')


if __name__ == '__main__':
    tot, per_hand = count_all_states()
    print('2a: total states (full tree, 4 hands, incl. root):', tot, '| showdown states per completed-hand index:', per_hand)
    tot2, _ = count_all_states(prune_at_goal=True)
    print('2a: total states when branches stop at goal:', tot2)
    report('BFS', bfs())
    report('DFS', dfs())
    report('Greedy', best_first(use_g=False))
    report('A*', best_first(use_g=True))