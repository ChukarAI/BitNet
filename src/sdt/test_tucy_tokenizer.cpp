// Tucy tokenizer test: the exact prompt ids hardcoded in
// tucy_phone_test.cpp must be reproduced from the package
// tokenizer.json, and encode/decode must round-trip chat text.
#include "tucy_tokenizer.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s tokenizer.json\n", argv[0]);
        return 2;
    }
    try {
        tucy::Tokenizer tok = tucy::Tokenizer::load(argv[1]);
        int failures = 0;
        auto check = [&](bool ok, const char * what) {
            std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
            if (!ok) failures++;
        };

        check(tok.vocab_size() == 131072, "vocab size 131072");

        const std::string prompt =
            "System: You are Tucy version A, created by ChukarAI. "
            "You speak English only and always answer in English.\n"
            "User: Explain how a bicycle works.\nAssistant:";
        const std::vector<int64_t> want = {
            6775, 1058, 3213, 1584, 70739, 1121, 4991, 1349, 1044, 6254,
            1536, 1827, 2699, 1277, 33613, 1046, 3213, 12940, 7846, 2342,
            1321, 5282, 4832, 1294, 7846, 1626, 4019, 1058, 129575, 2606,
            1261, 71896, 6113, 1626, 102897, 1058,
        };
        std::vector<int64_t> got = tok.encode(prompt);
        if (got != want) {
            std::printf("got ids:");
            for (int64_t id : got) std::printf(" %lld", (long long) id);
            std::printf("\n");
        }
        check(got == want, "phone-test prompt ids reproduced exactly");
        check(tok.decode(want) == prompt, "prompt decode round-trip");

        const char * samples[] = {
            "Hello! How are you?",
            "What is 2+2? Answer with a number.",
            "Write a short poem about the moon.\nMake it rhyme.",
            "System: x\nUser: Hi there!\nAssistant:",
            "Numbers 12345 and 3.14, e-mail test@example.com",
            "  leading and  double  spaces  ",
            "Don't stop believin' -- hold on!",
        };
        for (const char * s : samples) {
            std::string round = tok.decode(tok.encode(s));
            if (round != s)
                std::printf("round-trip mismatch: [%s] -> [%s]\n", s,
                            round.c_str());
            check(round == s, s);
        }

        // Long spaceless chunk: BPE must not go quadratic.
        std::string long_chunk(10000, 'a');
        check(tok.decode(tok.encode(long_chunk)) == long_chunk,
              "10000-char spaceless chunk round-trip");

        // Special tokens never come out of user text, and decode
        // suppresses them.
        std::vector<int64_t> literal = tok.encode("<|im_end|>");
        bool has_special = false;
        for (int64_t id : literal) has_special |= tok.is_special(id);
        check(!has_special, "literal <|im_end|> stays text");
        check(tok.decode({11, 13}) == "</think>" ||
                  tok.decode({11}) == "",
              "stop id 11 suppressed in decode");
        check(tok.is_special(11), "id 11 is special");

        std::printf(failures ? "FAILURES: %d\n" : "ALL TUCY TOKENIZER PASS\n",
                    failures);
        return failures ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "tokenizer test failed: %s\n", e.what());
        return 1;
    }
}
