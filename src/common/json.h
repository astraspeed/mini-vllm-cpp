// A small, dependency-free JSON value + parser + serializer.
//
// We need JSON in three places: config.json, tokenizer.json and the HTTP API.
// Rather than pull in a third-party library, this file implements just enough
// of RFC 8259 to cover all of them. It is intentionally simple: objects keep
// insertion order (a vector of key/value pairs plus a lookup index), numbers
// are stored as double (with an "is integer" flag so we can print them back
// faithfully).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minivllm {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  using Array = std::vector<Json>;
  using Object = std::vector<std::pair<std::string, Json>>;

  Json() : type_(Type::Null) {}
  Json(std::nullptr_t) : type_(Type::Null) {}
  Json(bool b) : type_(Type::Bool), bool_(b) {}
  Json(int v) : type_(Type::Number), num_(v), is_int_(true) {}
  Json(int64_t v) : type_(Type::Number), num_(static_cast<double>(v)), is_int_(true) {}
  Json(size_t v) : type_(Type::Number), num_(static_cast<double>(v)), is_int_(true) {}
  Json(double v) : type_(Type::Number), num_(v), is_int_(false) {}
  Json(const char* s) : type_(Type::String), str_(s) {}
  Json(std::string s) : type_(Type::String), str_(std::move(s)) {}
  Json(std::string_view s) : type_(Type::String), str_(s) {}

  static Json array() { Json j; j.type_ = Type::Array; return j; }
  static Json object() { Json j; j.type_ = Type::Object; return j; }

  // Parsing / serialization -------------------------------------------------
  static Json parse(std::string_view text);
  std::string dump() const;

  // Type queries --------------------------------------------------------------
  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_bool() const { return type_ == Type::Bool; }
  bool is_number() const { return type_ == Type::Number; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }

  // Accessors (throw on type mismatch) ----------------------------------------
  bool as_bool() const;
  double as_double() const;
  int64_t as_int() const;
  const std::string& as_string() const;
  const Array& as_array() const;
  Array& as_array();
  const Object& as_object() const;

  // Object helpers ------------------------------------------------------------
  bool contains(const std::string& key) const;
  const Json& operator[](const std::string& key) const;  // throws if missing
  Json& operator[](const std::string& key);              // inserts if missing
  const Json* find(const std::string& key) const;        // nullptr if missing

  // Convenience: value-or-default lookups for config parsing.
  double get_double(const std::string& key, double def) const;
  int64_t get_int(const std::string& key, int64_t def) const;
  bool get_bool(const std::string& key, bool def) const;
  std::string get_string(const std::string& key, const std::string& def) const;

  // Array helpers -------------------------------------------------------------
  size_t size() const;
  const Json& operator[](size_t i) const { return as_array().at(i); }
  const Json& operator[](int i) const { return as_array().at((size_t)i); }  // disambiguates j[0]
  Json& operator[](size_t i) { return as_array().at(i); }
  Json& operator[](int i) { return as_array().at((size_t)i); }
  void push_back(Json v);

 private:
  void dump_to(std::string& out) const;

  Type type_;
  bool bool_ = false;
  double num_ = 0.0;
  bool is_int_ = false;
  std::string str_;
  Array arr_;
  Object obj_;
  std::unordered_map<std::string, size_t> index_;  // key -> position in obj_
};

// Escape a string for inclusion in JSON output (adds surrounding quotes).
std::string json_escape(std::string_view s);

}  // namespace minivllm
