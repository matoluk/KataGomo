// Plain Monte-Carlo tree search (UCT) with uniformly random playouts, freestyle gomoku.
// It knows only the rules: an opponent for measuring the trained nets (see arena.py).
// Speaks the Gomocup protocol (START, RESTART, BEGIN, TURN, BOARD, INFO, ABOUT, END).
//
//   g++ -O3 -march=native -std=c++17 -o pure_mcts pure_mcts.cpp
//   ./pure_mcts --playouts 100000 [--c 1.0] [--seed 1]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int MAXN = 20;
constexpr int W = MAXN + 2;                    // board with a border, so no bounds checks
constexpr uint8_t EMPTY = 0, BORDER = 3;
constexpr int DIRS[4] = {1, W, W + 1, W - 1};

struct Rng {
  uint64_t s;
  uint32_t below(uint32_t n) {                 // xorshift64*, then multiply-shift into [0,n)
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return static_cast<uint32_t>(((s * 2685821657736338717ULL >> 32) * n) >> 32);
  }
};

struct Board {
  uint8_t cell[W * W];
  int size = 15, empties = 0;
  void reset(int n) {
    size = n;
    std::memset(cell, BORDER, sizeof(cell));
    for(int y = 0; y < n; y++)
      for(int x = 0; x < n; x++)
        cell[index(x, y)] = EMPTY;
    empties = n * n;
  }
  static int index(int x, int y) { return (y + 1) * W + (x + 1); }
  // places a stone and reports whether it completes five or more in a row
  bool play(int p, uint8_t color) {
    cell[p] = color;
    empties--;
    for(int d : DIRS) {
      int count = 1;
      for(int q = p + d; cell[q] == color; q += d) count++;
      for(int q = p - d; cell[q] == color; q -= d) count++;
      if(count >= 5) return true;
    }
    return false;
  }
};

struct Node {
  int move = -1;
  uint8_t mover = 0;                           // who played `move`
  int8_t terminal = -1;                        // winner (0 = draw) if the game ended with `move`
  int visits = 0;
  double score = 0;                            // sum of results from the mover's point of view
  bool expanded = false;
  std::vector<int> untried;
  std::vector<int> children;
};

int search(const Board& root, int playouts, double c, Rng& rng) {
  std::vector<Node> nodes;
  nodes.reserve(playouts + 1);
  nodes.emplace_back();
  nodes[0].mover = 2;                          // the engine (1) is to move at the root
  std::vector<int> path, free_cells;
  for(int it = 0; it < playouts; it++) {
    Board b = root;
    int node = 0;
    path.assign(1, 0);
    // selection and expansion
    while(nodes[node].terminal < 0) {
      if(!nodes[node].expanded) {
        nodes[node].expanded = true;
        for(int y = 0; y < b.size; y++)
          for(int x = 0; x < b.size; x++)
            if(b.cell[Board::index(x, y)] == EMPTY)
              nodes[node].untried.push_back(Board::index(x, y));
      }
      const uint8_t color = 3 - nodes[node].mover;
      if(!nodes[node].untried.empty()) {
        std::vector<int>& untried = nodes[node].untried;
        const uint32_t k = rng.below(untried.size());
        Node child;
        child.move = untried[k];
        child.mover = color;
        untried[k] = untried.back();
        untried.pop_back();
        if(b.play(child.move, color)) child.terminal = color;
        else if(b.empties == 0) child.terminal = 0;
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(std::move(child));     // may move the nodes, so index again below
        nodes[node].children.push_back(id);
        node = id;
        path.push_back(node);
        break;
      }
      const double logN = std::log(static_cast<double>(nodes[node].visits));
      double best = -1;
      int pick = -1;
      for(int id : nodes[node].children) {
        const Node& n = nodes[id];
        const double u = n.score / n.visits + c * std::sqrt(logN / n.visits);
        if(u > best) { best = u; pick = id; }
      }
      node = pick;
      path.push_back(node);
      b.play(nodes[node].move, color);
    }
    // random playout
    int winner = nodes[node].terminal;
    if(winner < 0) {
      free_cells.clear();
      for(int y = 0; y < b.size; y++)
        for(int x = 0; x < b.size; x++)
          if(b.cell[Board::index(x, y)] == EMPTY)
            free_cells.push_back(Board::index(x, y));
      uint8_t color = 3 - nodes[node].mover;
      winner = 0;
      for(size_t i = 0; i < free_cells.size(); i++, color = 3 - color) {
        std::swap(free_cells[i], free_cells[i + rng.below(free_cells.size() - i)]);
        if(b.play(free_cells[i], color)) { winner = color; break; }
      }
    }
    for(int id : path) {
      Node& n = nodes[id];
      n.visits++;
      n.score += winner == 0 ? 0.5 : (winner == n.mover ? 1.0 : 0.0);
    }
  }
  int best = -1, move = -1;
  double bestScore = -1;
  for(int id : nodes[0].children) {
    const Node& n = nodes[id];
    if(n.visits > best || (n.visits == best && n.score > bestScore)) {
      best = n.visits;
      bestScore = n.score;
      move = n.move;
    }
  }
  return move;
}

}  // namespace

int main(int argc, char** argv) {
  int playouts = 10000;
  double c = 1.0;
  uint64_t seed = std::random_device{}() | (static_cast<uint64_t>(std::random_device{}()) << 32);
  for(int i = 1; i + 1 < argc; i += 2) {
    const std::string key = argv[i];
    if(key == "--playouts") playouts = std::stoi(argv[i + 1]);
    else if(key == "--c") c = std::stod(argv[i + 1]);
    else if(key == "--seed") seed = std::stoull(argv[i + 1]);
    else { std::cerr << "unknown option " << key << "\n"; return 1; }
  }
  if(playouts < 1) { std::cerr << "--playouts must be positive\n"; return 1; }
  Rng rng{seed | 1};
  Board board;
  board.reset(15);

  auto answer = [&]() {
    if(board.empties == 0) { std::cout << "ERROR board is full" << std::endl; return; }
    const int p = search(board, playouts, c, rng);
    board.play(p, 1);
    std::cout << (p % W - 1) << "," << (p / W - 1) << std::endl;
  };
  auto place = [&](int x, int y, uint8_t color) {
    if(x < 0 || y < 0 || x >= board.size || y >= board.size || board.cell[Board::index(x, y)] != EMPTY)
      return false;
    board.play(Board::index(x, y), color);
    return true;
  };

  std::string line;
  while(std::getline(std::cin, line)) {
    if(!line.empty() && line.back() == '\r') line.pop_back();
    const std::string cmd = line.substr(0, line.find(' '));
    int x, y, n;
    if(cmd == "START") {
      if(std::sscanf(line.c_str(), "START %d", &n) == 1 && n >= 5 && n <= MAXN) {
        board.reset(n);
        std::cout << "OK" << std::endl;
      }
      else std::cout << "ERROR unsupported board size" << std::endl;
    }
    else if(cmd == "RESTART") { board.reset(board.size); std::cout << "OK" << std::endl; }
    else if(cmd == "BEGIN") answer();
    else if(cmd == "TURN") {
      if(std::sscanf(line.c_str(), "TURN %d,%d", &x, &y) == 2 && place(x, y, 2)) answer();
      else std::cout << "ERROR bad move" << std::endl;
    }
    else if(cmd == "BOARD") {
      board.reset(board.size);
      int who;
      while(std::getline(std::cin, line) && line.rfind("DONE", 0) != 0)
        if(std::sscanf(line.c_str(), "%d,%d,%d", &x, &y, &who) == 3)
          place(x, y, who == 1 ? 1 : 2);
      answer();
    }
    else if(cmd == "ABOUT") std::cout << "name=\"pure_mcts\", version=\"1\"" << std::endl;
    else if(cmd == "END") break;
    else if(cmd != "INFO") std::cout << "UNKNOWN " << cmd << std::endl;
  }
}
