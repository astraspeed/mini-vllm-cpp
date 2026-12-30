// make_starter: turn the instructor tree (the complete engine) into the
// student starter repository for the course.
//
// Lab solutions are fenced in the sources like this:
//
//     // @lab-begin lab03 Write the embedding kernel: one block per token ...
//     ... reference solution ...
//     // @lab-stub
//     //| not_implemented("lab03: embedding");
//     // @lab-end
//
// The tool copies the tree. For every fence whose lab is not yet released, it
// replaces the solution with the stub lines (the "//| " prefix is removed) and
// writes the lab's instruction as a TODO comment above them. With
// --solved-through N, labs 1..N keep their solutions; instructors use this
// to release reference code after a deadline. Stubs must compile: the starter
// tree builds, and that lab's tests fail until the student fills it in.
//
//   make_starter <instructor_root> <output_dir> [--solved-through N] [--list]
//
// Lab ids are "lab" followed by a number, optionally with a letter suffix
// ("lab05b"). The number decides ordering. The output directory must not
// exist yet; nothing outside it is modified.
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Paths (relative to the root) that never go to students.
const std::set<std::string> kSkipDirs = {"build", "models", ".git", "node_modules", "dist",
                                         "instructor", ".astro"};
const std::set<std::string> kTextExt = {".cpp", ".cu", ".h", ".cuh", ".txt", ".md", ".sh",
                                        ".cmake", ".json", ".mjs", ".js", ".astro", ".css",
                                        ".yml", ".yaml", ".gitignore"};

struct Stats {
  int files = 0, fences = 0, stubbed = 0;
  std::map<std::string, int> per_lab;
};

int lab_number(const std::string& id) {
  if (id.rfind("lab", 0) != 0 || id.size() < 4 || !std::isdigit((unsigned char)id[3]))
    throw std::runtime_error("bad lab id '" + id + "' (expected lab<N>)");
  return std::stoi(id.substr(3));
}

std::string trim_left(const std::string& s) {
  size_t i = s.find_first_not_of(" \t");
  return i == std::string::npos ? std::string() : s.substr(i);
}

std::string process(const std::string& text, const std::string& where, int solved_through,
                    Stats& st) {
  std::istringstream in(text);
  std::ostringstream out;
  std::string line;
  enum { Normal, Solution, Stub } state = Normal;
  std::string lab, instruction, indent;
  std::vector<std::string> solution, stub;
  int lineno = 0, begin_line = 0;
  bool trailing_newline = !text.empty() && text.back() == '\n';
  bool first = true;
  auto emit = [&](const std::string& l) {
    if (!first) out << '\n';
    out << l;
    first = false;
  };
  while (std::getline(in, line)) {
    ++lineno;
    const std::string t = trim_left(line);
    auto err = [&](const std::string& m) {
      return std::runtime_error(where + ":" + std::to_string(lineno) + ": " + m);
    };
    if (t.rfind("// @lab-begin", 0) == 0) {
      if (state != Normal) throw err("nested @lab-begin");
      std::istringstream ws(t.substr(13));
      ws >> lab;
      std::getline(ws, instruction);
      instruction = trim_left(instruction);
      lab_number(lab);
      indent = line.substr(0, line.size() - t.size());
      solution.clear();
      stub.clear();
      state = Solution;
      begin_line = lineno;
    } else if (t.rfind("// @lab-stub", 0) == 0) {
      if (state != Solution) throw err("@lab-stub outside a fence");
      state = Stub;
    } else if (t.rfind("// @lab-end", 0) == 0) {
      if (state == Normal) throw err("@lab-end without @lab-begin");
      ++st.fences;
      ++st.per_lab[lab];
      if (lab_number(lab) <= solved_through) {
        for (auto& l : solution) emit(l);
      } else {
        ++st.stubbed;
        emit(indent + "// TODO(" + lab + "): " + instruction);
        for (auto& l : stub) emit(l);
      }
      state = Normal;
    } else if (state == Solution) {
      solution.push_back(line);
    } else if (state == Stub) {
      // "<indent>//| code" -> "<indent>code"
      size_t p = line.find("//|");
      if (p == std::string::npos) throw err("stub lines must start with //|");
      std::string code = line.substr(p + 3);
      if (!code.empty() && code[0] == ' ') code.erase(0, 1);
      stub.push_back(line.substr(0, p) + code);
    } else {
      emit(line);
    }
  }
  if (state != Normal)
    throw std::runtime_error(where + ":" + std::to_string(begin_line) + ": unterminated @lab-begin");
  std::string r = out.str();
  if (trailing_newline) r += '\n';
  return r;
}

std::string read(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <instructor_root> <output_dir> [--solved-through N] [--list]\n",
                 argv[0]);
    return 2;
  }
  const fs::path root = fs::canonical(argv[1]);
  const fs::path outdir = argv[2];
  int solved = 0;
  bool list = false;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--solved-through" && i + 1 < argc) solved = std::stoi(argv[++i]);
    else if (a == "--list") list = true;
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  try {
    if (!list) {
      if (fs::exists(outdir)) throw std::runtime_error(outdir.string() + " already exists");
      fs::create_directories(outdir);
    }
    Stats st;
    for (auto it = fs::recursive_directory_iterator(root); it != fs::recursive_directory_iterator(); ++it) {
      const fs::path rel = fs::relative(it->path(), root);
      if (it->is_directory()) {
        if (kSkipDirs.count(it->path().filename().string()) ||
            it->path().filename().string().rfind("build", 0) == 0)
          it.disable_recursion_pending();
        else if (!list)
          fs::create_directories(outdir / rel);
        continue;
      }
      if (!it->is_regular_file()) continue;
      std::string name = it->path().filename().string();
      if (name.size() > 9 && name.substr(name.size() - 9) == ".nsys-rep") continue;
      std::string ext = it->path().extension().string();
      if (ext.empty()) ext = name;  // e.g. ".gitignore"
      if (kTextExt.count(ext)) {
        std::string body = process(read(it->path()), rel.string(), solved, st);
        ++st.files;
        if (!list) {
          std::ofstream o(outdir / rel, std::ios::binary);
          o << body;
          fs::permissions(outdir / rel, fs::status(it->path()).permissions());
        }
      } else if (!list) {
        fs::copy_file(it->path(), outdir / rel);
      }
    }
    std::printf("%d text files, %d lab fences (%d stubbed, solutions kept through lab %d)\n",
                st.files, st.fences, st.stubbed, solved);
    for (auto& [lab, n] : st.per_lab) std::printf("  %-8s %d fence%s\n", lab.c_str(), n, n == 1 ? "" : "s");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "make_starter: %s\n", e.what());
    return 1;
  }
  return 0;
}
