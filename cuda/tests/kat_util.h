// kat_util.h -- tiny helpers shared by the CPU and GPU test programs.
#pragma once
#include <cstdint>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static std::vector<uint8_t> unhex(const std::string& s) {
  std::vector<uint8_t> o(s.size() / 2);
  for (size_t i = 0; i < o.size(); i++) o[i] = (uint8_t)std::stoi(s.substr(2 * i, 2), nullptr, 16);
  return o;
}
static std::string hex(const uint8_t* p, size_t n) {
  static const char* d = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; i++) { s += d[p[i] >> 4]; s += d[p[i] & 15]; }
  return s;
}

typedef std::map<std::string, std::vector<uint8_t>> Rec;
static Rec parse_line(const std::string& line, std::string& type) {
  std::istringstream ss(line);
  ss >> type;
  Rec r; std::string tok;
  while (ss >> tok) {
    auto p = tok.find('=');
    const std::string key = tok.substr(0, p), val = tok.substr(p + 1);
    if (key == "ok") r[key] = std::vector<uint8_t>(1, (uint8_t)(val == "1"));  /* flag, not hex */
    else r[key] = unhex(val);
  }
  return r;
}

