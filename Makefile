.DEFAULT_GOAL := help

# Preserve literal transcripts and file names, including '$', when supplied as Make variables.
override TEXT := $(value TEXT)
override PROMPT := $(value PROMPT)
override REFERENCE := $(value REFERENCE)
override OUTPUT := $(value OUTPUT)
override DATA_ROOT := $(value DATA_ROOT)
export ENGINE DATA_ROOT ADMIN_BIND ADMIN_ORIGIN GPU REFERENCE PROMPT LANGUAGE OUTPUT_LANGUAGE TEXT OUTPUT LINES PYTHON

commands := doctor gpus configure prepare bootstrap deploy install console start stop restart reload upgrade \
            rollback probe status set-reference logs keys backup uninstall
.PHONY: help $(commands)
help:
	@printf '%s\n' 'make deploy [DATA_ROOT=/path/to/data] [ADMIN_BIND=auto|loopback|private-ip]' \
		'make doctor  |  make gpus  |  make keys  |  make status' \
		'make install ENGINE=index|gpt [GPU=auto|index|uuid]' \
		'make configure ENGINE=index|gpt [GPU=auto|index|uuid]' \
		'make prepare|bootstrap ENGINE=index|gpt' \
		'make set-reference ENGINE=index|gpt REFERENCE=voice.wav [PROMPT="..." LANGUAGE=zh]' \
		'make deploy ENGINE=index|gpt' \
		'make probe ENGINE=index|gpt OUTPUT=speech.wav [TEXT="..." OUTPUT_LANGUAGE=zh]' \
		'make start|stop|restart|reload|upgrade|rollback|status|logs [ENGINE=index|gpt]' \
		'make backup [OUTPUT=backup.tar.gz]  |  make uninstall' \
		'See docs/operations.md for backup contents and upgrade behavior.'

$(commands):
	@sh scripts/momo-tts $@
