CC = cc
CFLAGS = -O3 -Wall -Wextra -std=c99 -march=native -flto -DNDEBUG
LDFLAGS = -lzstd -lm -flto

ifeq ($(shell uname), Darwin)
    CFLAGS += -I/opt/homebrew/include -I/usr/local/include
    LDFLAGS := -L/opt/homebrew/lib -L/usr/local/lib $(LDFLAGS)
endif

jzip: jzip.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f jzip

.PHONY: clean
