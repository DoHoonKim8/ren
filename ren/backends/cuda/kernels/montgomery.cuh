#pragma once

template <typename T> struct RenWord;

template <> struct RenWord<unsigned int> {
  using signed_t = int;
  using wide_t = unsigned long long;
  using signed_wide_t = long long;
  static constexpr unsigned int bits = 32;
};

template <> struct RenWord<unsigned long long> {
  using signed_t = long long;
  using wide_t = unsigned __int128;
  using signed_wide_t = __int128;
  static constexpr unsigned int bits = 64;
};
