-- Cuántas preguntas hizo cada visitante en el día: el límite por visitante de POST /ask.
-- El free tier de Gemini da ~20 respuestas al DÍA para toda la API; sin límite, una sola persona (o un
-- bot) las gasta en un minuto y deja la demo caída para todos hasta el día siguiente.
--
-- En Postgres y no en memoria: el plan gratis de Render duerme la instancia tras ~15 min sin tráfico,
-- y un contador en memoria volvería a cero cada vez que despierta.
--
-- `client` es un hash con sal de la IP, nunca la IP: el límite no necesita saber quién es, y así la
-- tabla no guarda datos personales. Las filas viejas se borran solas (ver ldr.api.limits).
CREATE TABLE ask_usage (
    client text    NOT NULL,
    -- El día de Gemini: su cuota se renueva a medianoche, hora del Pacífico.
    day    date    NOT NULL,
    count  integer NOT NULL,
    PRIMARY KEY (client, day)
);
